#!/usr/bin/env python3
"""
LLM Planner with proper navigation and interaction positioning.
No GUI, just text output of primitive actions.
"""

import gym
import mini_behavior
import time
import re
from collections import deque
from typing import List, Dict, Any, Tuple, Optional
from groq import Groq

# ---------- Configuration ----------
GROQ_API_KEY = ""
MODEL = "llama-3.1-8b-instant"
MAX_TOKENS = 2048
TEMPERATURE = 0.2

client = Groq(api_key=GROQ_API_KEY)

# ---------- LLM helpers ----------
def ask_llm(prompt: str) -> str:
    print("\n=== PROMPT TO LLM ===\n", prompt, "...\n=====================")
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

def parse_high_level_plan(text: str) -> List[str]:
    lines = text.strip().split('\n')
    actions = []
    for line in lines:
        m = re.match(r'^\s*\d+\.\s*(.+)$', line)
        if m:
            actions.append(m.group(1).strip())
    return actions

# ---------- Environment state ----------
def get_env_state(env, ignore_types=('wall', 'door')):
    """
    Собирает полное состояние среды:
    - Для каждого объекта сохраняются ВСЕ клетки, которые он занимает.
    - Учитываются объекты внутри контейнеров и в руке агента.
    - Возвращает словарь с агентом и списком объектов.
    """
    objects = {}

    # 1. Сканируем все клетки сетки
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get_all_items(x, y)
            for obj in cell:
                if obj is None or obj.type in ignore_types:
                    continue
                name = getattr(obj, 'name', 'unknown')
                if name not in objects:
                    objects[name] = {
                        'type': obj.type,
                        'name': name,
                        'positions': set(),
                        'states': {}
                    }
                objects[name]['positions'].add((x, y))

                # Сохраняем только важные состояния
                if hasattr(obj, 'states'):
                    for state_name in obj.states:
                        try:
                            val = obj.check_abs_state(env, state_name)
                            if state_name in ('inside', 'onfloor', 'openable',
                                              'dustyable', 'stainable', 'sliceable',
                                              'cookable', 'toggleable'):
                                objects[name]['states'][state_name] = val
                        except:
                            pass

                # Информация о том, внутри чего лежит объект
                if hasattr(obj, 'inside_of') and obj.inside_of is not None:
                    container_name = getattr(obj.inside_of, 'name', 'unknown')
                    objects[name]['states']['inside'] = container_name

    # 2. Объекты, которые могут быть не в сетке (например, в руке агента)
    for obj_list in env.objs.values():
        for obj in obj_list:
            name = getattr(obj, 'name', 'unknown')
            if name not in objects:
                objects[name] = {
                    'type': obj.type,
                    'name': name,
                    'positions': set(),
                    'states': {}
                }
            # Добавляем все клетки объекта (если они известны)
            if hasattr(obj, 'all_pos') and obj.all_pos:
                for pos in obj.all_pos:
                    objects[name]['positions'].add(tuple(pos))
            elif hasattr(obj, 'cur_pos') and obj.cur_pos is not None:
                objects[name]['positions'].add(tuple(obj.cur_pos))

            # Состояния
            if hasattr(obj, 'states'):
                for state_name in obj.states:
                    try:
                        val = obj.check_abs_state(env, state_name)
                        if state_name in ('inside', 'onfloor', 'openable',
                                          'dustyable', 'stainable', 'sliceable',
                                          'cookable', 'toggleable'):
                            objects[name]['states'][state_name] = val
                    except:
                        pass
            if hasattr(obj, 'inside_of') and obj.inside_of is not None:
                container_name = getattr(obj.inside_of, 'name', 'unknown')
                objects[name]['states']['inside'] = container_name

    # 3. Отмечаем, если объект в руке агента
    if env.carrying is not None:
        carried_name = getattr(env.carrying, 'name', 'unknown')
        if carried_name in objects:
            objects[carried_name]['states']['held'] = True

    # Преобразуем set позиций в список (для сериализации)
    for obj_name in objects:
        objects[obj_name]['positions'] = sorted(list(objects[obj_name]['positions']))

    return {
        'agent': {'position': tuple(env.agent_pos), 'direction': env.agent_dir},
        'objects': list(objects.values())
    }


def format_state_text(state: Dict[str, Any]) -> str:
    """
    Форматирует состояние в простой текст.
    Для каждого объекта перечисляются все занимаемые клетки.
    Пример вывода:
    - cabinet_0 (type:cabinet) at cells (1,10), (1,11), (1,12), (2,10), (2,11), (2,12), state: on the floor
    - gym_shoe_0 (type:gym_shoe) at cells (1,10), state: on the floor
    """
    agent = state['agent']
    text = f"Agent position: {agent['position']}, direction: {agent['direction']} (0=east,1=south,2=west,3=north).\nObjects:\n"

    for obj in state['objects']:
        # Позиции
        if obj['positions']:
            cells_str = ', '.join(str(p) for p in obj['positions'])
            pos_str = f"cells {cells_str}"
        else:
            pos_str = "unknown location"

        # Где находится объект?
        if obj['states'].get('held'):
            location = "held by agent"
        elif 'inside' in obj['states'] and obj['states']['inside']:
            location = f"inside {obj['states']['inside']}"
        else:
            location = "on the floor (not inside anything)"

        # Дополнительные значимые состояния (только если True)
        extras = []
        if obj['states'].get('openable'):
            extras.append("openable")
        if obj['states'].get('dustyable'):
            extras.append("dusty")
        if obj['states'].get('stainable'):
            extras.append("stained")
        if obj['states'].get('sliceable'):
            extras.append("sliceable")
        if obj['states'].get('cookable'):
            extras.append("cookable")
        if obj['states'].get('toggleable'):
            extras.append("toggleable")

        state_str = location
        if extras:
            state_str += " (" + ", ".join(extras) + ")"

        text += f"- {obj['name']} (type:{obj['type']}) at {pos_str}, state: {state_str}\n"

    return text


def goal_text_cleaning_kitchen() -> str:
    return """The mission is complete when ALL of the following are true:
1. The blender is on top of the countertop.
2. The soap is next to the sink.
3. There is a cabinet such that vegetable_oil is inside it AND plate is NOT inside it.
4. There is a cabinet such that vegetable_oil is NOT inside it AND plate IS inside it.
5. No cabinet is dusty (dustyable = False).
6. The plate is not stained (stainable = False).
7. The rag is either inside the sink or next to the sink.
8. The casserole and the apple are both inside the electric_refrigerator.
"""

def goal_text_collect_misplaced() -> str:
    return "All socks, gym_shoe, necklace, notebook must be on top of table_1."

def goal_text_laying_wood() -> str:
    return "All plywood pieces are on the floor and each plywood is next to at least one other plywood."

def goal_text_making_tea() -> str:
    return """The mission is complete when: the lemon_0 needs to be slice (sliceable), 
    and the teapot_0 is on the stove_0 (on top), and the tea_bag_0 is in the same compartment as the teapot_0 (in the same place), 
    and the tea bag_0 is absorbent (can be soaked), and the stove is on (toggled on)"""
def goal_text_install_printer() -> str:
    return "printer_0 on top of table_0 ande printer_0 toggled on"

def get_universal_affordances() -> str:
    """
    Universal hardcoded lists of objects and their affordances.
    """
    return """
## UNIVERSAL OBJECT AFFORDANCES (what you can do with objects):

### 1. OPEN/CLOSE (can open and close):
   - cabinet
   - door
   - drawer
   - fridge / refrigerator
   - oven
   - microwave
   - dishwasher
   - washing_machine
   - trash_can (with lid)
   - chest
   - box

### 2. TOGGLE (can turn on/off):
   - stove
   - oven
   - microwave
   - light_switch
   - tv
   - lamp
   - faucet
   - shower
   - washing_machine
   - dishwasher
   - electric_kettle
   - coffee_maker
   - toaster
   - fan
   - heater

### 3. PICKUP (can pick up - small movable objects):
   - knife
   - spoon
   - fork
   - plate
   - bowl
   - cup
   - glass
   - apple
   - banana
   - lemon
   - carrot
   - tomato
   - lettuce
   - bread
   - cheese
   - meat
   - egg
   - hammer
   - screwdriver
   - wrench
   - scissors
   - remote
   - phone
   - book
   - pen
   - paper
   - sock
   - shoe
   - necklace
   - hat
   - glove
   - tea_bag
   - teapot
   - pan
   - pot
   - sponge
   - towel
   - rag
   - soap
   - vegetable_oil
   - casserole
   - blender
   - printer
   - plywood

### 4. DROP_IN (can place objects on/in - containers/surfaces):
   - cabinet (inside)
   - drawer (inside)
   - refrigerator (inside)
   - electric_refrigerator (inside)
   - oven (inside)
   - microwave (inside)
   - dishwasher (inside)
   - washing_machine (inside)
   - trash_can (inside)
   - table (on top)
   - countertop (on top)
   - shelf (on top)
   - stove (on top)
   - sink (in/on)
   - bed (on)
   - floor (use 'drop' command, not drop_in)

### 5. SLICE (can be sliced - requires knife in environment):
   - lemon
   - tomato
   - onion
   - carrot
   - cucumber
   - cheese
   - bread
   - meat
   - apple

### 6. COOK (can be cooked - requires heatSource turned on):
   - meat
   - egg
   - vegetable
   - soup
   - pasta
   - rice

## OBJECTS YOU CANNOT PICKUP (furniture/large appliances):
   - cabinet
   - table
   - countertop
   - stove
   - refrigerator
   - electric_refrigerator
   - shelf
   - sink
   - bed
   - door
   - wall
   - floor
   - washing_machine
   - dishwasher
   - oven
   - microwave

## CRITICAL RULES:
   1. You can only hold ONE object at a time
   2. Use 'drop_in <container>' to place held object on/into container
   3. Use 'drop' (no arguments) to drop held object on the floor
   4. For objects 'inside' a container: go_to <object> -> open <container> -> pickup <object>
   5. Check object's state in environment description to see if it is inside something or has special properties
"""
# ---------- Prompt ----------

def build_high_level_prompt(env_state: Dict[str, Any], goal_description: str) -> str:
    state_text = format_state_text(env_state)
    
    return f"""
YOU ARE A ROBOT PLANNER. OUTPUT ONLY A NUMBERED LIST OF ACTIONS. NO EXPLANATIONS.


 GOLDEN RULES (NEVER BREAK)
1. ONE OBJECT AT A TIME. Hold at most ONE object.
2. Pattern: pickup X → (drop X OR drop_in X OR slice X OR cook X) → pickup Y
3. To get object from container: go_to <object> → open <container> → pickup <object>
4. To put object onto surface: go_to <surface> → drop_in <surface>   (NO open)
5. To put object into container: go_to <container> → open <container> → drop_in <container>
6. NEVER use 'open' on tables, countertops, shelves, stoves, beds, floors.
 SURFACES (do NOT open, just go_to + drop_in)

table, countertop, shelf, stove, bed, floor (use 'drop' for floor and table, not drop_in)

 CONTAINERS (must open before pickup or drop_in)
cabinet, drawer, refrigerator, electric_refrigerator, oven, microwave, dishwasher, washing_machine, trash_can

 ALLOWED COMMANDS (use EXACTLY these)
go_to <object_name>
open <container_name>
pickup <object_name>
drop
drop_in <surface_or_container_name>
toggle <appliance_name>
slice <object_name>
cook <object_name>

CORRECT PATTERNS
1. Pick up object from container (e.g., cabinet):
   go_to lemon_0
   open cabinet_0
   pickup lemon_0

2. Place object onto surface (e.g., table):
   go_to table_1
   drop_in table_1

3. Place object into container (e.g., refrigerator):
   go_to electric_refrigerator_0
   open electric_refrigerator_0
   drop_in electric_refrigerator_0

4. Slice object (requires knife, but knife may be in hand or nearby):
   pickup lemon_0
   slice lemon_0
   (then drop or drop_in)

5. Toggle appliance:
   go_to stove_0
   toggle stove_0

 WRONG PATTERNS (NEVER DO):
- open table_1         (table is a surface, not openable)
- drop_in cabinet_0 without opening first
- pickup second object while holding first
- drop_in table or floor - NEVER!


CURRENT ENVIRONMENT STATE
{state_text}

GOAL
{goal_description}

NOW PRODUCE YOUR PLAN (numbered list ONLY):
"""

# ---------- Navigation and passability ----------
def is_cell_passable(env, x: int, y: int) -> bool:
    """Check if agent can enter cell (x,y). Considers walls, furniture, and doors."""
    if not (0 <= x < env.width and 0 <= y < env.height):
        return False
    items = env.grid.get_all_items(x, y)
    for obj in items:
        if obj is None:
            continue
        if obj.type == 'wall':
            return False
        # If object has can_overlap attribute and it's False -> blocking
        if hasattr(obj, 'can_overlap') and not obj.can_overlap:
            # Special case: doors can be open
            if obj.type == 'door':
                if hasattr(obj, 'states') and 'openable' in obj.states:
                    if obj.check_abs_state(env, 'openable'):
                        continue  # open door is passable
                return False
            # Other furniture (table, cabinet, stove, etc.) blocks
            return False
    return True

def get_neighbors(env, pos: Tuple[int, int]) -> List[Tuple[Tuple[int, int], int]]:
    x, y = pos
    neighbors = []
    for dx, dy, d in [(1,0,0), (0,1,1), (-1,0,2), (0,-1,3)]:
        nx, ny = x + dx, y + dy
        if is_cell_passable(env, nx, ny):
            neighbors.append(((nx, ny), d))
    return neighbors

def bfs_path(env, start: Tuple[int, int], target: Tuple[int, int]) -> Optional[List[int]]:
    if start == target:
        return []
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        for next_pos, direction in get_neighbors(env, pos):
            if next_pos in visited:
                continue
            new_path = path + [direction]
            if next_pos == target:
                return new_path
            visited.add(next_pos)
            queue.append((next_pos, new_path))
    return None

def path_to_actions(start_dir: int, path_dirs: List[int]) -> List[str]:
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
            else:  # 180 deg turn
                actions.append("turn_left")
                cur_dir = (cur_dir - 1) % 4
        actions.append("move_forward")
    return actions

def find_object_by_name(env, name: str):
    for obj_list in env.objs.values():
        for obj in obj_list:
            if getattr(obj, 'name', None) == name:
                return obj
    for x in range(env.width):
        for y in range(env.height):
            for obj in env.grid.get_all_items(x, y):
                if obj and getattr(obj, 'name', None) == name:
                    return obj
    return None

def get_object_position(obj):
    if hasattr(obj, 'all_pos') and obj.all_pos:
        return obj.all_pos[0]
    if hasattr(obj, 'cur_pos') and obj.cur_pos is not None:
        return tuple(obj.cur_pos)
    return None


def find_approach_position(env, target_obj):
    """
    Возвращает ((x,y), direction), где (x,y) — клетка для агента,
    direction — направление взгляда, чтобы target_obj оказался прямо перед агентом.
    """
    obj_cells = get_all_cells(target_obj)
    if not obj_cells:
        return None

    # 1. Идеальный случай: агент стоит снаружи и смотрит на клетку объекта
    for (tx, ty) in obj_cells:
        for dx, dy, direction in [(1,0,0), (0,1,1), (-1,0,2), (0,-1,3)]:
            ax, ay = tx - dx, ty - dy          # позиция агента
            if is_cell_passable(env, ax, ay):
                # Проверяем, что перед агентом действительно клетка объекта
                if (ax + dx, ay + dy) == (tx, ty):
                    return ((ax, ay), direction)

    # 2. Если нет идеальной, ищем любую соседнюю клетку (неидеально, но хоть что-то)
    for (tx, ty) in obj_cells:
        for dx, dy, direction in [(1,0,0), (0,1,1), (-1,0,2), (0,-1,3)]:
            ax, ay = tx + dx, ty + dy
            if is_cell_passable(env, ax, ay):
                print(f"Warning: non-ideal approach for {target_obj.name} at {(ax,ay)} direction {direction}")
                return ((ax, ay), direction)
    return None

def get_all_cells(obj):
    """Возвращает список всех клеток, занимаемых объектом."""
    if hasattr(obj, 'all_pos') and obj.all_pos:
        return obj.all_pos
    if hasattr(obj, 'cur_pos') and obj.cur_pos is not None:
        return [tuple(obj.cur_pos)]
    return []

def get_adjacent_passable_cells(env, obj):
    """
    Возвращает список ((x,y), required_direction) для всех проходимых клеток,
    соседних с obj, где required_direction — направление взгляда агента,
    чтобы смотреть прямо на объект.
    """
    obj_cells = get_all_cells(obj)
    adjacent = []
    for ox, oy in obj_cells:
        for dx, dy, dir_from_obj in [(1,0,0), (0,1,1), (-1,0,2), (0,-1,3)]:
            nx, ny = ox + dx, oy + dy
            if is_cell_passable(env, nx, ny):
                # Направление от (nx,ny) к (ox,oy) противоположно dir_from_obj
                required_dir = (dir_from_obj + 2) % 4
                adjacent.append(((nx, ny), required_dir))
    return adjacent

def go_to_interact(env, target_name: str) -> bool:
    """
    Подходит к объекту target_name так, чтобы оказаться в соседней проходимой клетке
    и смотреть прямо на объект. Возвращает True, если успешно, иначе False.
    """
    obj = find_object_by_name(env, target_name)
    if not obj:
        print(f"Object '{target_name}' not found")
        return False

    candidates = get_adjacent_passable_cells(env, obj)
    if not candidates:
        print(f"No passable adjacent cells for '{target_name}'")
        return False

    start_pos = tuple(env.agent_pos)
    # Выбираем ближайшую клетку (манхэттенское расстояние)
    best_cell = None
    best_dir = None
    best_dist = float('inf')
    for cell, direction in candidates:
        dist = abs(cell[0] - start_pos[0]) + abs(cell[1] - start_pos[1])
        if dist < best_dist:
            best_dist = dist
            best_cell = cell
            best_dir = direction

    # Перемещаемся к выбранной клетке
    if start_pos != best_cell:
        path = bfs_path(env, start_pos, best_cell)
        if path is None:
            print(f"No path to approach '{target_name}'")
            return False
        for prim_action in path_to_actions(env.agent_dir, path):
            done = execute_primitive(env, prim_action)
            if done or is_mission_complete(env):
                return True

    # Поворачиваемся, чтобы смотреть на объект
    while env.agent_dir != best_dir:
        diff = (best_dir - env.agent_dir) % 4
        if diff == 1:
            execute_primitive(env, "turn_right")
        elif diff == 3:
            execute_primitive(env, "turn_left")
        else:  # diff == 2, разворот
            execute_primitive(env, "turn_left")

    if is_mission_complete(env):
        return True
    return True

# ---------- Primitive execution ----------
ACTION_MAP = {}

def init_action_map(env):
    # Базовые действия без уровней
    ACTION_MAP["turn_left"] = env.actions.left
    ACTION_MAP["turn_right"] = env.actions.right
    ACTION_MAP["move_forward"] = env.actions.forward
    ACTION_MAP["drop_in"] = env.actions.drop_in
    ACTION_MAP["open"] = env.actions.open
    ACTION_MAP["close"] = env.actions.close
    ACTION_MAP["toggle"] = env.actions.toggle
    ACTION_MAP["cook"] = env.actions.cook
    ACTION_MAP["slice"] = env.actions.slice
    # Для pickup и drop будем использовать список действий, их инициализируем отдельно
    ACTION_MAP["pickup_actions"] = [env.actions.pickup_0, env.actions.pickup_1, env.actions.pickup_2]
    ACTION_MAP["drop_actions"] = [env.actions.drop_0, env.actions.drop_1, env.actions.drop_2]

def execute_primitive(env, action_name: str) -> bool:
    # Специальная обработка для pickup
    if action_name == "pickup":
        for act in ACTION_MAP["pickup_actions"]:
            _, _, done, _ = env.step(act)
            print(f"  pickup (trying level {ACTION_MAP['pickup_actions'].index(act)})")
            if done or is_mission_complete(env):
                return True
        return False
    # Специальная обработка для drop
    elif action_name == "drop":
        for act in ACTION_MAP["drop_actions"]:
            _, _, done, _ = env.step(act)
            print(f"  drop (trying level {ACTION_MAP['drop_actions'].index(act)})")
            if done or is_mission_complete(env):
                return True
        return False
    # Остальные действия
    else:
        act = ACTION_MAP.get(action_name)
        if act is None:
            print(f"Unknown primitive: {action_name}")
            return False
        _, _, done, _ = env.step(act)
        print(f"  {action_name}")
        if done or is_mission_complete(env):
            return True
        return False
    
def execute_high_level_plan(env, plan: List[str]) -> bool:
    for action_str in plan:
        parts = action_str.strip().split()
        if not parts:
            continue
        cmd = parts[0]
        args = parts[1:]
        if cmd == "go_to":
            if not args:
                print("go_to requires object name")
                return False
            if not go_to_interact(env, args[0]):
                return False
            if is_mission_complete(env):
                return True
        elif cmd in ["pickup", "drop", "open", "close", "toggle", "cook", "slice"]:
            if execute_primitive(env, cmd):
                return True
            if is_mission_complete(env):
                return True
        elif cmd == "drop_in":
            if len(args) != 1:
                print(f"drop_in requires container name, got {args}")
                return False
            if not go_to_interact(env, args[0]):  # args[0] - это контейнер
                return False
            if execute_primitive(env, "drop_in"):
                return True
            if is_mission_complete(env):
                return True
        else:
            print(f"Unknown command: {cmd}")
            return False
    if is_mission_complete(env):
        return True
    return False

def is_mission_complete(env) -> bool:
    if hasattr(env, '_end_conditions'):
        try:
            return env._end_conditions()
        except:
            return False
    return False
# ---------- Main ----------
def run_mission(env_name: str, goal_func):
    print(f"\n=== Starting {env_name} ===")
    env = gym.make(env_name)
    env.reset()
    init_action_map(env)

    state = get_env_state(env)
    goal = goal_func() if callable(goal_func) else goal_func
    prompt = build_high_level_prompt(state, goal)
    print("Asking LLM for high-level plan...")
    llm_out = ask_llm(prompt)
    plan = parse_high_level_plan(llm_out)

    print("\n=== HIGH-LEVEL PLAN ===")
    for i, act in enumerate(plan, 1):
        print(f"{i}. {act}")

    print("\n=== EXECUTING PLAN (primitive actions) ===")
    success = execute_high_level_plan(env, plan)
    if success:
        print("\n✅ Mission completed successfully!")
    else:
        print("\n❌ Mission execution finished without success (done not reached).")

    env.close()

if __name__ == "__main__":
    # Choose mission:
    #run_mission("MiniGrid-CollectMisplacedItems-16x16-N2-v0", goal_text_collect_misplaced)
    #run_mission("MiniGrid-LayingWoodFloors-16x16-N2-v0", goal_text_laying_wood)
    #run_mission("MiniGrid-MakingTea-16x16-N2-v0", goal_text_making_tea)
    run_mission("MiniGrid-InstallingAPrinter-16x16-N2-v0", goal_text_install_printer)
    #run_mission("MiniGrid-CleaningUpTheKitchenOnly-16x16-N2-v0", goal_text_cleaning_kitchen)