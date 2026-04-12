#!/usr/bin/env python3
"""
Two-stage planner for mini_behavior missions (no validation) using Groq API.
1. Narrative plan with strict reasoning about preconditions.
2. Convert to JSON actions (allow any output, no checks).
"""

import gym
import mini_behavior
import json
import re
import os
import time
from groq import Groq

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY environment variable")

MODEL = "llama-3.1-8b-instant"   # актуальная модель Groq
NARRATIVE_TEMP = 0.6
CONVERSION_TEMP = 0.1
MAX_TOKENS = 1024

client = Groq(api_key=GROQ_API_KEY)

def ask_llm(prompt: str, temperature: float = 0.5) -> str:
    """Отправляет запрос к Groq с логированием и rate limiting."""
    print("\n" + "="*80)
    print(">>> PROMPT SENT TO LLM:")
    print("="*80)
    print(prompt)
    print("="*80)
    
    # Rate limiting: 30 запросов в минуту → задержка 2 секунды
    time.sleep(2)
    
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=MODEL,
                temperature=temperature,
                max_tokens=MAX_TOKENS,
            )
            answer = response.choices[0].message.content
            break
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            if attempt < 2:
                time.sleep(5)
            else:
                raise RuntimeError(f"LLM call failed after 3 attempts: {e}")
    
    print("\n<<< LLM RESPONSE:")
    print(answer)
    print("="*80)
    return answer

def extract_json(text: str):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON array found")
    return json.loads(match.group(0))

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
The mission is complete when ALL of the following are true:
1. The blender is on top of the countertop.
2. The soap is next to the sink.
3. There is a cabinet such that vegetable_oil is inside it AND plate is NOT inside it.
4. There is a cabinet such that vegetable_oil is NOT inside it AND plate IS inside it.
5. No cabinet is dusty (dustyable = False).
6. The plate is not stained (stainable = False).
7. The rag is either inside the sink or next to the sink.
8. The casserole and the apple are both inside the electric_refrigerator.
"""

def build_narrative_prompt(env, state_dict):
    mission = getattr(env, "mission", "unknown mission")
    
    non_pickable_types = {
        'cabinet', 'electric_refrigerator', 'sink', 'countertop', 'bin',
        'ashcan', 'bed', 'box', 'bucket', 'car', 'chair', 'door',
        'shelf', 'shower', 'sofa', 'stove', 'table', 'wall'
    }
    pickable = []
    non_pickable = []
    for obj in state_dict["objects"]:
        if obj['type'] in non_pickable_types:
            non_pickable.append(obj['name'])
        else:
            pickable.append(obj['name'])
    
    objects_lines = []
    for obj in state_dict["objects"]:
        relevant_states = ['dustyable', 'stainable', 'openable', 'toggleable', 'inside', 'onfloor', 'inhandofrobot']
        state_strs = []
        for s in relevant_states:
            if s in obj["states"]:
                state_strs.append(f"{s}={obj['states'][s]}")
        state_info = ", ".join(state_strs) if state_strs else "no relevant states"
        objects_lines.append(f"- {obj['name']} (type: {obj['type']}, pos={obj['positions']}, {state_info})")
    objects_text = "\n".join(objects_lines)
    
    prompt = f"""
You are a high‑level planner for a cleaning robot.

MISSION: {mission}

SUCCESS CONDITIONS (all must become true):
{mission_success_conditions_text()}

CURRENT STATE:
- Agent position: {state_dict['agent']['position']}
- Agent facing: {['right','down','left','up'][state_dict['agent']['direction']]}
- Objects:
{objects_text}

CLASSIFICATION:
- **Pickable objects** (can be picked up and carried): {', '.join(pickable) if pickable else 'none'}
- **Non-pickable objects** (furniture, containers – do NOT attempt to pick them up): {', '.join(non_pickable) if non_pickable else 'none'}

RULES FOR ACTION SEQUENCE:

1. **Moving**: Use "go_to X" to move adjacent to object X.
2. **Picking up**: Only pickable objects can be picked up. Before "pick_up X", you must have executed "go_to X".
3. **Dropping**: 
   - To drop a held object onto the current cell (floor, surface), use "drop" (no arguments). 
   - To place a held object **inside** a container (e.g., fridge, cabinet, bin), use "drop_in Y" where Y is the container. You must be adjacent to Y.
   - Before any drop or drop_in, you must be holding the object (i.e., you have picked it up and not dropped yet).
4. **Toggling**: turn on/off, or wet an object, use "toggle Z". You must be adjacent to Z.
5. **Opening/Closing**: For containers that can be opened/closed, use "open Y" or "close Y".
6. **Cooking/Slicing**: Use "cook W" or "slice W" if applicable, but only if holding the appropriate tool (this is rarely needed in basic cleaning tasks).
7. **Never invent objects**. Use only exact names from the OBJECTS list above.
8. **Plan must satisfy all SUCCESS CONDITIONS**. You may need to move objects into/out of containers, clean surfaces, etc.

Now, generate a step‑by‑step plan in plain English. For each action, be explicit: "go_to object_name", "pick_up object_name", "drop", "drop_in container_name", "toggle object_name", etc. Do not skip necessary steps (e.g., always go_to before pick_up). Do not include low‑level movements (forward, turn). Write the plan below:
"""
    return prompt

def build_conversion_prompt(narrative, env, state_dict):
    mission = getattr(env, "mission", "unknown mission")
    
    non_pickable_types = {
        'cabinet', 'electric_refrigerator', 'sink', 'countertop', 'bin',
        'ashcan', 'bed', 'box', 'bucket', 'car', 'chair', 'door',
        'shelf', 'shower', 'sofa', 'stove', 'table', 'wall'
    }
    pickable = []
    non_pickable = []
    for obj in state_dict["objects"]:
        if obj['type'] in non_pickable_types:
            non_pickable.append(obj['name'])
        else:
            pickable.append(obj['name'])
    
    objects_text = "\n".join([f"- {obj['name']} (type: {obj['type']})" for obj in state_dict["objects"]])
    
    actions_desc = """
ALLOWED ACTIONS (use exactly these formats):
- go_to(object_name)   – move to the object (object must exist)
- pick_up(object_name) – pick up a pickable object (only from pickable list)
- drop                – drop held item onto current cell (no arguments, just "drop")
- toggle(object_name)  – toggle state (clean, turn on/off, wet, etc.)
- open(object_name)    – open a container (if it has openable state)
- close(object_name)   – close a container
- drop_in(object_name) – put held item **inside** the container (container must be non-pickable)
"""

    prompt = f"""
You are a translator. Convert the following natural‑language plan into a JSON list of concrete actions.

MISSION: {mission}
SUCCESS CONDITIONS (all must become true):
{mission_success_conditions_text()}

AVAILABLE OBJECTS (use exact names):
{objects_text}

Pickable objects (can be used with pick_up): {', '.join(pickable) if pickable else 'none'}
Non-pickable objects (do NOT use pick_up on them): {', '.join(non_pickable) if non_pickable else 'none'}

{actions_desc}

NATURAL LANGUAGE PLAN:
{narrative}

INSTRUCTIONS:
- Output ONLY a valid JSON list. No extra text before or after.
- Each element of the list must be a string exactly matching one of the allowed action formats.
- For "drop", write just "drop" (no arguments, no parentheses).
- Do NOT use pick_up on non-pickable objects.
- Do NOT invent object names. Use only from the AVAILABLE OBJECTS list.
- Follow the exact sequence described in the natural language plan.

IMPORTANT SYNTAX RULES:
- Always use parentheses: go_to(soap_0), NOT go_to soap_0.
- drop_in takes ONLY the container name, NOT the item being dropped.
- For drop, write exactly "drop".
- Do NOT add extra words like "next to sink_0". Use go_to(sink_0) then drop.

EXAMPLE (correct format):
Natural language: "go_to blender_0, pick_up blender_0, go_to countertop_0, drop"
JSON: ["go_to(blender_0)", "pick_up(blender_0)", "go_to(countertop_0)", "drop"]
Output ONLY the JSON list:
"""
    return prompt

def get_narrative_plan(env, state_dict):
    prompt = build_narrative_prompt(env, state_dict)
    narrative = ask_llm(prompt, temperature=NARRATIVE_TEMP)
    return narrative

def convert_narrative_to_actions(narrative, env, state_dict):
    prompt = build_conversion_prompt(narrative, env, state_dict)
    response = ask_llm(prompt, temperature=CONVERSION_TEMP)
    try:
        plan = extract_json(response)
        return plan
    except Exception as e:
        print(f"[Conversion] Failed to parse JSON: {e}")
        return None

def two_stage_planner(env, state_dict):
    print("\n" + "="*60)
    print("STAGE 1: NARRATIVE PLAN (with strict reasoning)")
    print("="*60)
    narrative = get_narrative_plan(env, state_dict)
    if not narrative:
        return None
    print("\n" + "="*60)
    print("STAGE 2: CONVERT TO JSON ACTIONS (no validation)")
    print("="*60)
    actions = convert_narrative_to_actions(narrative, env, state_dict)
    return actions

def main():
    env = gym.make("MiniGrid-CleaningUpTheKitchenOnly-16x16-N2-v0")
    env.reset()
    state = get_state(env)

    print("="*60)
    print("TWO-STAGE PLANNER (Groq API)")
    print("="*60)
    
    plan = two_stage_planner(env, state)
    if plan:
        print("\n" + "="*60)
        print("FINAL JSON PLAN:")
        print("="*60)
        print(json.dumps(plan, indent=2))
    else:
        print("Failed to generate plan.")

if __name__ == "__main__":
    main()