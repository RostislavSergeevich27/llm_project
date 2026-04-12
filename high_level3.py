#!/usr/bin/env python3
"""
Hierarchical planner for mini_behavior missions using Groq API.
Full state (with all object properties) is passed to the planner.
"""

import gym
import mini_behavior
import json
import re
import os
import time
from typing import List, Dict
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY environment variable")

MODEL = "llama-3.1-8b-instant"
DECOMPOSITION_TEMP = 0.4
PLANNING_TEMP = 0.2
MAX_TOKENS = 1024

client = Groq(api_key=GROQ_API_KEY, timeout=60.0, max_retries=3)

def ask_llm(prompt: str, temperature: float = 0.3) -> str:
    print("\n" + "="*80)
    print(">>> PROMPT SENT TO LLM:")
    print("="*80)
    print(prompt)
    print("="*80)
    time.sleep(2)  # rate limiting
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=MODEL,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
        )
        answer = response.choices[0].message.content
    except Exception as e:
        print(f"LLM request failed: {e}. Retrying after 5 seconds...")
        time.sleep(5)
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=MODEL,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
        )
        answer = response.choices[0].message.content
    print("\n<<< LLM RESPONSE:")
    print(answer)
    print("="*80)
    return answer

def extract_json_list(text: str):
    matches = re.findall(r"\[.*?\]", text, re.DOTALL)
    if not matches:
        raise ValueError("No JSON array found")
    if len(matches) == 1:
        return json.loads(matches[0])
    combined = []
    for m in matches:
        try:
            lst = json.loads(m)
            if isinstance(lst, list):
                combined.extend(lst)
        except:
            pass
    return combined

# ----------------------------------------------------------------------
# Полное состояние (с координатами и всеми состояниями объектов)
# ----------------------------------------------------------------------
def get_state(env):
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
    return """
1. The blender is on top of the countertop.
2. The soap is next to the sink.
3. There is a cabinet such that vegetable_oil is inside it AND plate is NOT inside it.
4. There is a cabinet such that vegetable_oil is NOT inside it AND plate IS inside it.
5. No cabinet is dusty.
6. The plate is not stained.
7. The rag is either inside the sink or next to the sink.
8. The casserole and the apple are both inside the electric_refrigerator.
"""

def get_coarse_state(state_dict: Dict) -> str:
    """Грубое состояние для декомпозиции: имя, тип и ключевые флаги (без координат)."""
    lines = []
    for obj in state_dict["objects"]:
        relevant = []
        for k, v in obj["states"].items():
            if k in ['dustyable', 'stainable', 'inside', 'onfloor', 'inhandofrobot', 'openable']:
                relevant.append(f"{k}={v}")
        state_str = ", ".join(relevant) if relevant else "no special states"
        lines.append(f"- {obj['name']} (type: {obj['type']}) – {state_str}")
    return "\n".join(lines)

# ----------------------------------------------------------------------
# Декомпозитор (4-5 подзадач)
# ----------------------------------------------------------------------
def decompose_goal(env, state_dict: Dict) -> List[str]:
    mission = getattr(env, "mission", "unknown mission")
    conditions = mission_success_conditions_text()
    coarse_state = get_coarse_state(state_dict)
    
    prompt = f"""
You are a task decomposer for a house robot.

MISSION: {mission}

SUCCESS CONDITIONS:
{conditions}

CURRENT STATE (coarse, without coordinates):
{coarse_state}

INSTRUCTIONS:
- Break the mission into 3-8 logical subgoals.
- Each subgoal must be actionable.
- You MUST include a subgoal for cleaning: "Remove dust from cabinets and stains from plate by moving rag to them".
- Combine related placements (e.g., putting casserole and apple into fridge).
- Use exact object names.
- Output a JSON list of strings.

Example:
["Put blender on countertop", "Store casserole and apple in electric_refrigerator", "Put soap next to sink and rag inside sink", "Put vegetable oil in one cabinet and plate in a different cabinet", "Clean cabinets and plate using rag"]

Output ONLY the JSON list:
"""
    response = ask_llm(prompt, temperature=DECOMPOSITION_TEMP)
    try:
        subgoals = extract_json_list(response)
        if isinstance(subgoals, list) and all(isinstance(s, str) for s in subgoals):
            if len(subgoals) > 5:
                subgoals = subgoals[:5]
            return subgoals
        else:
            return []
    except Exception as e:
        print(f"Decomposition error: {e}")
        return []

# ----------------------------------------------------------------------
# Планировщик для одной подзадачи (с полным состоянием)
# ----------------------------------------------------------------------
def plan_subgoal(subgoal: str, env, state_dict: Dict) -> List[str]:
    mission = getattr(env, "mission", "unknown mission")
    
    # Детальное описание: позиции + все состояния
    objects_detail = []
    for obj in state_dict["objects"]:
        states_str = ", ".join([f"{k}={v}" for k, v in obj["states"].items()])
        objects_detail.append(f"- {obj['name']} ({obj['type']}) at {obj['positions']}, states: {states_str}")
    objects_text = "\n".join(objects_detail)
    
    # Классификация pickable/non-pickable
    non_pickable_types = {'cabinet', 'electric_refrigerator', 'sink', 'countertop', 'bin',
                          'ashcan', 'bed', 'box', 'bucket', 'car', 'chair', 'door',
                          'shelf', 'shower', 'sofa', 'stove', 'table', 'wall'}
    pickable = [obj['name'] for obj in state_dict["objects"] if obj['type'] not in non_pickable_types]
    non_pickable = [obj['name'] for obj in state_dict["objects"] if obj['type'] in non_pickable_types]
    
    actions_desc = """
ALLOWED ACTIONS (use EXACTLY these formats):
- go_to(object_name)
- pick_up(object_name)   (only for pickable objects)
- drop                   (no arguments)
- open(object_name)
- close(object_name)
- drop_in(object_name)   (container must be non-pickable)

FORBIDDEN: "clean", "toggle", "wash", "wipe" – do NOT use them.
"""
    
    # Специальные инструкции в зависимости от подзадачи
    extra = ""
    if "different cabinet" in subgoal.lower() or "one cabinet" in subgoal.lower():
        extra = """
SPECIAL RULE FOR THIS SUBGOAL: You MUST put the two objects into TWO DIFFERENT cabinets.
Example: to put oil in cabinet_1 and plate in cabinet_0:
["go_to(vegetable_oil_0)", "pick_up(vegetable_oil_0)", "go_to(cabinet_1)", "drop_in(cabinet_1)", "go_to(plate_0)", "pick_up(plate_0)", "go_to(cabinet_0)", "drop_in(cabinet_0)"]
"""
    elif "clean" in subgoal.lower() or "remove dust" in subgoal.lower():
        extra = """
CLEANING RULE: Dust and stains are automatically removed when a cleaning tool (rag) is in the same cell as the object. To clean a cabinet or plate:
- First, pick up the rag: go_to(rag_0), pick_up(rag_0)
- Then, for each object to clean, go_to(object) and then drop (or drop_in if container) to place rag on it.
Example for cleaning cabinet_1 and plate_0:
["go_to(rag_0)", "pick_up(rag_0)", "go_to(cabinet_1)", "drop", "go_to(plate_0)", "drop"]
Note: Use drop (not drop_in) for surfaces like cabinets and plates.
"""
    
    prompt = f"""
You are a low-level planner. Given a subgoal and the current detailed state, output a JSON list of primitive actions.

MISSION: {mission}

SUBGOAL: {subgoal}

DETAILED CURRENT STATE:
- Agent position: {state_dict['agent']['position']}
- Objects:
{objects_text}

Pickable: {', '.join(pickable)}
Non-pickable: {', '.join(non_pickable)}

{actions_desc}
{extra}

CRITICAL RULES:
1. To put an object INSIDE a container: go_to(object), pick_up(object), go_to(container), drop_in(container).
2. To put an object on a surface or next to something: go_to(object), pick_up(object), go_to(location), drop.
3. Always go_to before pick_up. Always pick_up before drop or drop_in.
4. If the subgoal involves multiple placements, output a SINGLE JSON list with all actions in order.
5. Use the exact object names as they appear in the state.
6. Output ONLY a JSON list of strings.

Now generate the action sequence for the subgoal above.
Output ONLY the JSON list:
"""
    response = ask_llm(prompt, temperature=PLANNING_TEMP)
    try:
        actions = extract_json_list(response)
        if isinstance(actions, list) and all(isinstance(a, str) for a in actions):
            allowed_prefixes = ('go_to(', 'pick_up(', 'drop', 'open(', 'close(', 'drop_in(')
            actions = [a for a in actions if any(a.startswith(p) for p in allowed_prefixes)]
            actions = ["drop" if a.startswith("drop(") else a for a in actions]
            return actions
        else:
            return []
    except Exception as e:
        print(f"Planning error: {e}")
        return []

# ----------------------------------------------------------------------
# Главный иерархический планировщик
# ----------------------------------------------------------------------
def hierarchical_planner(env, state_dict: Dict) -> List[str]:
    print("="*60)
    print("STAGE 1: DECOMPOSING MISSION INTO SUBGOALS (4-5)")
    print("="*60)
    subgoals = decompose_goal(env, state_dict)
    if not subgoals:
        print("Decomposition failed.")
        return []
    print(f"\nDecomposed into {len(subgoals)} subgoals:")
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
    
    # Пост-проверка: разные шкафы для масла и тарелки
    oil_cabinet = None
    plate_cabinet = None
    for i, act in enumerate(full_plan):
        if "drop_in" in act and "vegetable_oil" in act:
            oil_cabinet = act.split("(")[1].split(")")[0]
        if "drop_in" in act and "plate" in act:
            plate_cabinet = act.split("(")[1].split(")")[0]
    if oil_cabinet and plate_cabinet and oil_cabinet == plate_cabinet:
        print(f"\nWARNING: Both oil and plate were placed into {oil_cabinet}. They must be in different cabinets!")
    
    return full_plan

def main():
    env = gym.make("MiniGrid-CleaningUpTheKitchenOnly-16x16-N2-v0")
    env.reset()
    state = get_state(env)
    plan = hierarchical_planner(env, state)
    if plan:
        print("\n" + "="*60)
        print(f"FULL PLAN ({len(plan)} actions)")
        print("="*60)
        print(json.dumps(plan, indent=2))
    else:
        print("No plan generated.")

if __name__ == "__main__":
    main()