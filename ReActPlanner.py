#!/usr/bin/env python3
"""
ReAct Agent for Mini-BEHAVIOR — uses raw output of get_all_objects_and_states.
"""

import gym
import mini_behavior
import time
import re
import json
from collections import deque
from typing import List, Dict, Any, Tuple, Optional
from groq import Groq

# ---------- Configuration ----------
GROQ_API_KEY = ""
MODEL = "llama-3.1-8b-instant"
MAX_TOKENS = 2048
TEMPERATURE = 0.2
MAX_STEPS = 50

client = Groq(api_key=GROQ_API_KEY)

# ---------- LLM helper ----------
def ask_llm(prompt: str) -> str:
    time.sleep(3)
    print("\n=== PROMPT TO LLM ===")
    print(prompt, "...\n=====================")
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=MODEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(3)
    raise RuntimeError("LLM call failed")

# ---------- Environment state extraction (your function, unchanged) ----------
def get_all_objects_and_states(env, ignore_types=['wall']):
    objects = set()

    # Объекты в сетке
    for x in range(env.width):
        for y in range(env.height):
            cell_objs = env.grid.get_all_items(x, y)
            if cell_objs:
                for obj in cell_objs:
                    if obj is not None and obj.type not in ignore_types:
                        objects.add(obj)

    # Объекты вне сетки (например, в руке)
    for obj_list in env.objs.values():
        if obj_list:
            for obj in obj_list:
                if obj is not None and obj.type not in ignore_types:
                    objects.add(obj)

    # Информация об агенте
    agent_info = {
        'position': tuple(env.agent_pos),  # (x, y)
        'direction': env.agent_dir,        # 0-3
    }

    # Собираем информацию об объектах
    objects_info = []
    for obj in objects:
        obj_info = {
            'type': obj.type,
            'name': getattr(obj, 'name', 'unknown'),
            'pos': getattr(obj, 'cur_pos', None) if not hasattr(obj, 'all_pos') else obj.all_pos,
            'states': {}
        }
        if hasattr(obj, 'states'):
            for state_name in obj.states.keys():
                try:
                    value = obj.check_abs_state(env, state_name)
                    obj_info['states'][state_name] = value
                except Exception:
                    continue
        objects_info.append(obj_info)

    return {
        'agent': agent_info,
        'objects': objects_info
    }

# ---------- Goal texts ----------
def goal_text_install_printer() -> str:
    return "printer_0 on top of table_0 and printer_0 toggled on"


# ---------- Affordances ----------
def get_affordances_text() -> str:
    return """
## AFFORDANCES
OPEN/CLOSE: cabinet, drawer, refrigerator, oven, microwave, dishwasher
TOGGLE: stove, oven, microwave, light_switch, faucet
PICKUP: knife, spoon, plate, apple, lemon, tea_bag, teapot, rag, soap, vegetable_oil, casserole, blender, printer, plywood, sock, shoe, necklace, notebook
DROP_IN (container): cabinet, drawer, refrigerator, oven, microwave
DROP_IN (surface): table, countertop, shelf, stove, sink, bed
SLICE (needs knife): lemon, tomato, carrot, bread, cheese
COOK (needs heat on): meat, egg, vegetable

RULES:
- Hold max 1 object.
- To get from container: go_to X → open container → pickup X
- To place on surface: go_to surface → drop_in surface (NO open)
- To place in container: go_to container → open container → drop_in container
- NEVER open table/countertop/shelf/stove/bed/floor.
- Action 'pickup' has NO argument. Action 'drop' has NO argument.
- Action 'drop_in' requires a target (container or surface).
"""

# ---------- Navigation (unchanged from your working version) ----------
def is_cell_passable(env, x, y):
    if not (0 <= x < env.width and 0 <= y < env.height):
        return False
    items = env.grid.get_all_items(x, y)
    for obj in items:
        if obj is None:
            continue
        if obj.type == 'wall':
            return False
        if hasattr(obj, 'can_overlap') and not obj.can_overlap:
            if obj.type == 'door' and hasattr(obj, 'states') and 'openable' in obj.states:
                if obj.check_abs_state(env, 'openable'):
                    continue
            return False
    return True

def get_neighbors(env, pos):
    x,y = pos
    neighbors = []
    for dx,dy,d in [(1,0,0),(0,1,1),(-1,0,2),(0,-1,3)]:
        nx,ny = x+dx, y+dy
        if is_cell_passable(env, nx, ny):
            neighbors.append(((nx,ny), d))
    return neighbors

def bfs_path(env, start, target):
    if start == target:
        return []
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        for next_pos, d in get_neighbors(env, pos):
            if next_pos in visited:
                continue
            new_path = path + [d]
            if next_pos == target:
                return new_path
            visited.add(next_pos)
            queue.append((next_pos, new_path))
    return None

def path_to_actions(start_dir, path_dirs):
    actions = []
    cur_dir = start_dir
    for next_dir in path_dirs:
        while cur_dir != next_dir:
            diff = (next_dir - cur_dir) % 4
            if diff == 1:
                actions.append("turn_right")
                cur_dir = (cur_dir + 1) % 4
            elif diff == 3:
                actions.append("turn_left")
                cur_dir = (cur_dir - 1) % 4
            else:
                actions.append("turn_left")
                cur_dir = (cur_dir - 1) % 4
        actions.append("move_forward")
    return actions

def find_object_by_name(env, name):
    for obj_list in env.objs.values():
        for obj in obj_list:
            if getattr(obj, 'name', None) == name:
                return obj
    for x in range(env.width):
        for y in range(env.height):
            for obj in env.grid.get_all_items(x,y):
                if obj and getattr(obj, 'name', None) == name:
                    return obj
    return None

def get_all_cells(obj):
    if hasattr(obj, 'all_pos') and obj.all_pos:
        return obj.all_pos
    if hasattr(obj, 'cur_pos') and obj.cur_pos is not None:
        return [tuple(obj.cur_pos)]
    return []

def get_adjacent_passable_cells(env, obj):
    obj_cells = get_all_cells(obj)
    adjacent = []
    for ox,oy in obj_cells:
        for dx,dy,dir_from_obj in [(1,0,0),(0,1,1),(-1,0,2),(0,-1,3)]:
            nx,ny = ox+dx, oy+dy
            if is_cell_passable(env, nx, ny):
                required_dir = (dir_from_obj + 2) % 4
                adjacent.append(((nx,ny), required_dir))
    return adjacent

def is_agent_next_to_object(env, target_name, tolerance=1):
    obj = find_object_by_name(env, target_name)
    if not obj:
        return False
    obj_cells = get_all_cells(obj)
    agent_pos = tuple(env.agent_pos)
    for ox, oy in obj_cells:
        if abs(agent_pos[0] - ox) + abs(agent_pos[1] - oy) <= tolerance:
            return True
    return False

def go_to_interact(env, target_name):
    if is_agent_next_to_object(env, target_name):
        return True
    obj = find_object_by_name(env, target_name)
    if not obj:
        return False
    candidates = get_adjacent_passable_cells(env, obj)
    if not candidates:
        return False
    start_pos = tuple(env.agent_pos)
    best_cell, best_dir = min(candidates, key=lambda c: abs(c[0][0]-start_pos[0])+abs(c[0][1]-start_pos[1]))
    if start_pos != best_cell:
        path = bfs_path(env, start_pos, best_cell)
        if not path:
            return False
        for act in path_to_actions(env.agent_dir, path):
            execute_primitive(env, act)
    while env.agent_dir != best_dir:
        diff = (best_dir - env.agent_dir) % 4
        if diff == 1:
            execute_primitive(env, "turn_right")
        elif diff == 3:
            execute_primitive(env, "turn_left")
        else:
            execute_primitive(env, "turn_left")
    return True

# ---------- Primitive execution ----------
ACTION_MAP = {}

def init_action_map(env):
    ACTION_MAP["turn_left"] = env.actions.left
    ACTION_MAP["turn_right"] = env.actions.right
    ACTION_MAP["move_forward"] = env.actions.forward
    ACTION_MAP["open"] = env.actions.open
    ACTION_MAP["close"] = env.actions.close
    ACTION_MAP["toggle"] = env.actions.toggle
    ACTION_MAP["cook"] = env.actions.cook
    ACTION_MAP["slice"] = env.actions.slice
    ACTION_MAP["drop_in"] = env.actions.drop_in
    ACTION_MAP["pickup_actions"] = [env.actions.pickup_0, env.actions.pickup_1, env.actions.pickup_2]
    ACTION_MAP["drop_actions"] = [env.actions.drop_0, env.actions.drop_1, env.actions.drop_2]

def execute_primitive(env, action_name: str) -> Tuple[bool, bool, str]:
    if action_name == "pickup":
        for act in ACTION_MAP["pickup_actions"]:
            _, _, done, _ = env.step(act)
            if done:
                return True, True, json.dumps(get_all_objects_and_states(env), indent=2, default=str)
        return False, False, json.dumps(get_all_objects_and_states(env), indent=2, default=str)
    elif action_name == "drop":
        for act in ACTION_MAP["drop_actions"]:
            _, _, done, _ = env.step(act)
            if done:
                return True, True, json.dumps(get_all_objects_and_states(env), indent=2, default=str)
        return False, False, json.dumps(get_all_objects_and_states(env), indent=2, default=str)
    else:
        act = ACTION_MAP.get(action_name)
        if act is None:
            return False, False, json.dumps(get_all_objects_and_states(env), indent=2, default=str)
        _, _, done, _ = env.step(act)
        return True, done, json.dumps(get_all_objects_and_states(env), indent=2, default=str)

def is_mission_complete(env) -> bool:
    if hasattr(env, '_end_conditions'):
        try:
            return env._end_conditions()
        except:
            return False
    return False

# ---------- ReAct prompt (raw state dump) ----------
def build_react_prompt(goal: str, history: List[Dict[str, str]], current_state_raw: str) -> str:
    history_text = ""
    for h in history[-5:]:
        history_text += f"Thought: {h['thought']}\nAction: {h['action']}\nObservation (raw state):\n{h['observation']}\n\n"
    
    return f"""
You are a ReAct agent in a household gridworld.

{get_affordances_text()}

GOAL:
{goal}

CURRENT ENVIRONMENT STATE (raw JSON from get_all_objects_and_states):
{current_state_raw}

PREVIOUS STEPS:
{history_text if history_text else "(None)"}

Now respond in EXACT format:
Thought: <your reasoning>
Action: <go_to X | open X | pickup | drop | drop_in X | toggle X | slice X | cook X>

IMPORTANT:
- 'pickup' and 'drop' have NO arguments.
- 'go_to' requires object name.
- 'drop_in' requires target.
"""

def parse_react_response(text: str) -> Tuple[str, str]:
    thought = ""
    action = ""
    for line in text.strip().split('\n'):
        if line.startswith("Thought:"):
            thought = line.replace("Thought:", "").strip()
        elif line.startswith("Action:"):
            raw = line.replace("Action:", "").strip()
            parts = raw.split()
            if parts and parts[0] in ["pickup", "drop"]:
                action = parts[0]
            else:
                action = raw
    return thought, action

# ---------- Main ReAct loop ----------
def run_react_agent(env_name: str, goal_func):
    print(f"\n=== ReAct Agent: {env_name} ===")
    env = gym.make(env_name)
    env.reset()
    init_action_map(env)
    goal = goal_func() if callable(goal_func) else goal_func

    history = []
    step = 0
    done = False

    while step < MAX_STEPS and not done:
        step += 1
        print(f"\n--- Step {step} ---")

        state_raw = json.dumps(get_all_objects_and_states(env), indent=2, default=str)
        prompt = build_react_prompt(goal, history, state_raw)

        llm_output = ask_llm(prompt)
        thought, action = parse_react_response(llm_output)

        print(f"Thought: {thought}")
        print(f"Action: {action}")

        if not action:
            print("No valid action, stopping")
            break

        parts = action.strip().split()
        cmd = parts[0]
        args = parts[1:] if len(parts) > 1 else []

        if cmd == "go_to" and args:
            success = go_to_interact(env, args[0])
            new_obs = json.dumps(get_all_objects_and_states(env), indent=2, default=str)
        elif cmd == "open":
            if args:
                go_to_interact(env, args[0])
            _, done, new_obs = execute_primitive(env, "open")
        elif cmd == "close":
            _, done, new_obs = execute_primitive(env, "close")
        elif cmd == "toggle":
            _, done, new_obs = execute_primitive(env, "toggle")
        elif cmd == "cook":
            _, done, new_obs = execute_primitive(env, "cook")
        elif cmd == "slice":
            _, done, new_obs = execute_primitive(env, "slice")
        elif cmd == "drop_in":
            if args:
                go_to_interact(env, args[0])
            _, done, new_obs = execute_primitive(env, "drop_in")
        elif cmd == "pickup":
            _, done, new_obs = execute_primitive(env, "pickup")
        elif cmd == "drop":
            _, done, new_obs = execute_primitive(env, "drop")
        else:
            print(f"Unknown command: {cmd}")
            new_obs = state_raw

        history.append({
            "thought": thought,
            "action": action,
            "observation": new_obs[:800]
        })

        if done or is_mission_complete(env):
            print("\n✅ Mission completed!")
            break

    if not done and step >= MAX_STEPS:
        print("\n❌ Max steps reached without completion.")

    env.close()

# ---------- Run ----------
if __name__ == "__main__":
    run_react_agent("MiniGrid-InstallingAPrinter-16x16-N2-v0", goal_text_install_printer)