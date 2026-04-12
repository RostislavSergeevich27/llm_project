#!/usr/bin/env python3
"""
Hierarchical planner for mini_behavior missions.
1. Decompose goal into subgoals (high-level, no coordinates).
2. For each subgoal, plan primitive actions using detailed state.
3. Concatenate all actions.
"""

import gym
import mini_behavior
import requests
import json
import re
from typing import List, Dict, Any

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

def ask_llm(prompt: str, model: str = "qwen2.5:7b", temperature: float = 0.3, max_tokens: int = 1024, timeout: int = 500) -> str:
    print("\n" + "="*80)
    print(">>> PROMPT SENT TO LLM:")
    print("="*80)
    print(prompt)
    print("="*80)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens}
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    response = resp.json()["response"]
    print("\n<<< LLM RESPONSE:")
    print(response)
    print("="*80)
    return response

def extract_json(text: str):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON array found")
    return json.loads(match.group(0))

def get_state(env):
    """Получить детальное состояние (с координатами) – как раньше."""
    objects = {}
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get_all_items(x, y)
            if not cell:
                continue
            for obj in cell:
                if obj is None or obj.type == 'wall':
                    continue
                name = getattr(obj, "name", "unknown")
                if name not in objects:
                    objects[name] = {"type": obj.type, "name": name, "positions": [], "states": {}}
                objects[name]["positions"].append((x, y))
                if hasattr(obj, "states"):
                    for s in obj.states:
                        try:
                            objects[name]["states"][s] = obj.check_abs_state(env, s)
                        except:
                            pass
    return {
        "agent": {"position": tuple(env.agent_pos), "direction": env.agent_dir},
        "objects": list(objects.values())
    }

def mission_success_conditions_text() -> str:
    """Условия успеха – можно вынести в отдельную функцию или читать из env."""
    return """
1. The blender is on top of the countertop.
2. The soap is next to the sink.
3. There is a cabinet such that vegetable_oil is inside it AND plate is NOT inside it.
4. There is a cabinet such that vegetable_oil is NOT inside it AND plate IS inside it.
5. No cabinet is dusty (dustyable = False).
6. The plate is not stained (stainable = False).
7. The rag is either inside the sink or next to the sink.
8. The casserole and the apple are both inside the electric_refrigerator.
"""

def get_coarse_state(state_dict: Dict) -> str:
    """
    Грубое состояние для декомпозиции (без координат, только типы и важные флаги).
    """
    lines = []
    for obj in state_dict["objects"]:
        # Отбираем только состояния, важные для декомпозиции
        relevant = []
        for k, v in obj["states"].items():
            if k in ['dustyable', 'stainable', 'inside', 'onfloor', 'inhandofrobot', 'toggleable', 'openable']:
                relevant.append(f"{k}={v}")
        state_str = ", ".join(relevant) if relevant else "no special states"
        lines.append(f"- {obj['name']} (type: {obj['type']}) – {state_str}")
    return "\n".join(lines)

def decompose_goal(env, state_dict: Dict) -> List[str]:
    """
    Этап 1: разбить миссию на подзадачи (субголы).
    """
    mission = getattr(env, "mission", "unknown mission")
    conditions = mission_success_conditions_text()
    coarse_state = get_coarse_state(state_dict)
    
    prompt = f"""
You are a task decomposer for a cleaning robot.

MISSION: {mission}

SUCCESS CONDITIONS (all must become true):
{conditions}

CURRENT STATE (coarse, without coordinates):
{coarse_state}

TASK:
Break the mission into 4-8 logical subgoals. Each subgoal should be a short, clear statement that can be achieved independently (or sequentially). Do not include low-level actions like "go_to". Use natural language.

Example subgoals for a different kitchen task:
- "Put the blender on the countertop"
- "Place the soap next to the sink"
- "Put the casserole and apple inside the fridge"
- "Clean the dusty cabinets"
- "Remove stain from the plate"
- "Put the rag next to or inside the sink"
- "Ensure vegetable oil and plate are in different cabinets"

Write the subgoals as a JSON list of strings. Output ONLY the JSON list.
"""
    response = ask_llm(prompt, temperature=0.4)
    try:
        subgoals = extract_json(response)
        if isinstance(subgoals, list) and all(isinstance(s, str) for s in subgoals):
            return subgoals
        else:
            print("Warning: decomposed subgoals not in correct format, using default.")
            return []
    except Exception as e:
        print(f"Decomposition error: {e}")
        return []

def plan_subgoal(subgoal: str, env, state_dict: Dict) -> List[str]:
    """
    Этап 2: для одной подзадачи сгенерировать JSON-список примитивных действий.
    Используем детальное состояние (с координатами).
    """
    mission = getattr(env, "mission", "unknown mission")
    
    # Формируем детальное описание объектов (с позициями и всеми состояниями)
    objects_detail = []
    for obj in state_dict["objects"]:
        states_str = ", ".join([f"{k}={v}" for k, v in obj["states"].items()])
        objects_detail.append(f"- {obj['name']} ({obj['type']}) at {obj['positions']}, states: {states_str}")
    objects_text = "\n".join(objects_detail)
    
    # Классификация pickable/non-pickable (как раньше)
    non_pickable_types = {'cabinet', 'electric_refrigerator', 'sink', 'countertop', 'bin',
                          'ashcan', 'bed', 'box', 'bucket', 'car', 'chair', 'door',
                          'shelf', 'shower', 'sofa', 'stove', 'table', 'wall'}
    pickable = [obj['name'] for obj in state_dict["objects"] if obj['type'] not in non_pickable_types]
    non_pickable = [obj['name'] for obj in state_dict["objects"] if obj['type'] in non_pickable_types]
    
    actions_desc = """
ALLOWED ACTIONS (use exactly these formats, with parentheses):
- go_to(object_name)
- pick_up(object_name)   (only for pickable objects)
- drop                   (no arguments)
- toggle(object_name)
- open(object_name)
- close(object_name)
- drop_in(object_name)   (container must be non-pickable)
"""
    
    prompt = f"""
You are a low-level planner. Given a subgoal and the current detailed state, output a JSON list of primitive actions.

MISSION: {mission}

SUBGOAL: {subgoal}

DETAILED CURRENT STATE:
- Agent position: {state_dict['agent']['position']}
- Objects:
{objects_text}

Pickable objects (can pick_up): {', '.join(pickable)}
Non-pickable objects (do NOT pick_up): {', '.join(non_pickable)}

{actions_desc}

RULES:
- Before pick_up, you must go_to that object.
- Before drop or drop_in, you must be holding the object.
- drop_in puts the held item inside the container.
- drop drops the held item on the current cell (floor or surface).
- Use open/close if the container has openable=True.
- Keep the plan short (typically 3-10 actions).
- Output ONLY a JSON list of strings, e.g.:
  ["go_to(blender_0)", "pick_up(blender_0)", "go_to(countertop_0)", "drop"]

Now, generate the action sequence for the subgoal above.
Output ONLY the JSON list:
"""
    response = ask_llm(prompt, temperature=0.2)
    try:
        actions = extract_json(response)
        if isinstance(actions, list) and all(isinstance(a, str) for a in actions):
            return actions
        else:
            print(f"Warning: invalid actions for subgoal '{subgoal}', skipping.")
            return []
    except Exception as e:
        print(f"Planning error for subgoal '{subgoal}': {e}")
        return []

def hierarchical_planner(env, state_dict: Dict) -> List[str]:
    """
    Полный иерархический план: декомпозиция + планирование подзадач.
    """
    print("="*60)
    print("STAGE 1: DECOMPOSING MISSION INTO SUBGOALS")
    print("="*60)
    subgoals = decompose_goal(env, state_dict)
    if not subgoals:
        print("Decomposition failed. Returning empty plan.")
        return []
    
    print("\nDecomposed subgoals:")
    for i, sg in enumerate(subgoals, 1):
        print(f"{i}. {sg}")
    
    full_plan = []
    print("\n" + "="*60)
    print("STAGE 2: PLANNING EACH SUBGOAL")
    print("="*60)
    for i, sg in enumerate(subgoals, 1):
        print(f"\n--- Planning subgoal {i}/{len(subgoals)}: {sg} ---")
        actions = plan_subgoal(sg, env, state_dict)
        if actions:
            full_plan.extend(actions)
            print(f"Actions: {actions}")
        else:
            print(f"Failed to plan subgoal {i}. Skipping.")
    
    return full_plan

def main():
    env = gym.make("MiniGrid-CleaningUpTheKitchenOnly-16x16-N2-v0")
    env.reset()
    state = get_state(env)
    
    print("="*60)
    print("HIERARCHICAL PLANNER")
    print("="*60)
    plan = hierarchical_planner(env, state)
    
    if plan:
        print("\n" + "="*60)
        print("FULL JSON PLAN (concatenated actions)")
        print("="*60)
        print(json.dumps(plan, indent=2))
    else:
        print("No plan generated.")

if __name__ == "__main__":
    main()