#!/usr/bin/env python3

import gym
import mini_behavior
import requests
import time
import json
import re
from typing import Optional, Tuple

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

# =========================
# ===== LLM ===============
# =========================

def mission_success_condition(mission: str) -> str:
    if "install a printer" in mission.lower():
        return "The printer must be placed on top of a table and toggled on."
    return "Complete the mission as described."

def build_prompt(env, state_dict):
    mission = getattr(env, "mission", "Unknown mission")
    agent_pos = state_dict["agent"]["position"]
    agent_dir = state_dict["agent"]["direction"]
    dir_names = ["right", "down", "left", "up"]
    agent_dir_name = dir_names[agent_dir]

    objects_text = ""
    for obj in state_dict["objects"]:
        states_str = ", ".join([f"{k}={v}" for k, v in obj["states"].items()])
        if not states_str:
            states_str = "no states"
        objects_text += f"- {obj['type']} {obj['name']}: pos={obj['positions']}, states: {states_str}\n"

    return f"""
You are a planner for a robot in a gridworld environment.

MISSION:
{mission}

SUCCESS CONDITION:
{mission_success_condition(mission)}

STATE:
- map size: {env.width} x {env.height}
- agent position: {agent_pos}
- agent facing: {agent_dir_name}

OBJECTS:
{objects_text}

AVAILABLE ACTIONS:
- go_to(object_name)
- pick_up(object_name)
- drop
- toggle(object_name)
- open(object_name)
- close(object_name)
- cook(object_name)
- slice(object_name)
- drop_in(object_name)

IMPORTANT:
- drop takes NO arguments (correct: "drop")
- Do NOT output move_forward / turn_left / turn_right
- Use object names exactly as given

OUTPUT:
Return ONLY a JSON list of actions.
""".strip()

def ask_llm(prompt: str,
            model: str = "gemma3:4b",
            temperature: float = 0.2,
            max_tokens: int = 1024,
            timeout: int = 600) -> Tuple[Optional[str], float, int]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens}
    }
    start = time.time()
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["response"], time.time() - start, 0

def extract_json(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found")
    return json.loads(match.group(0))

# =========================
# ===== STATE =============
# =========================

def get_state(env):
    objects = {}
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get_all_items(x, y)
            if not cell:
                continue
            for obj in cell:
                if obj is None:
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

# =========================
# ===== NAVIGATION ========
# =========================

def turn_to(env, target_dir):
    diff = (target_dir - env.agent_dir) % 4
    if diff == 1:
        env.step(env.actions.right)
    elif diff == 3:
        env.step(env.actions.left)
    elif diff == 2:
        env.step(env.actions.right)
        env.step(env.actions.right)

def go_to_adjacent(env, target_positions):
    ax, ay = env.agent_pos
    tx, ty = min(target_positions, key=lambda p: abs(p[0]-ax) + abs(p[1]-ay))
    print(f"\n[GO_TO] Ближайшая цель: ({tx}, {ty}) из {target_positions}")
    step_count = 0
    while True:
        x, y = env.agent_pos
        if abs(tx - x) + abs(ty - y) == 1:
            dx = tx - x
            dy = ty - y
            if dx == 1: target_dir = 0
            elif dx == -1: target_dir = 2
            elif dy == 1: target_dir = 1
            else: target_dir = 3
            turn_to(env, target_dir)
            return False
        dx = tx - x
        dy = ty - y
        if abs(dx) > abs(dy):
            nx, ny = x + (1 if dx > 0 else -1), y
            target_dir = 0 if dx > 0 else 2
        else:
            nx, ny = x, y + (1 if dy > 0 else -1)
            target_dir = 1 if dy > 0 else 3
        turn_to(env, target_dir)
        _, _, done, _ = env.step(env.actions.forward)
        if done:
            print("[GO_TO] Миссия завершена во время движения!")
            return True
        step_count += 1
        if step_count > 50:
            print("[GO_TO] Лимит шагов, выхожу")
            return False

# =========================
# ===== EXECUTION =========
# =========================

def execute_plan(env, plan, initial_state):
    current_state = initial_state
    for step in plan:
        print("EXEC:", step)
        name_to_obj = {o["name"]: o for o in current_state["objects"]}
        if step.startswith("go_to"):
            name = step.split("(")[1].split(")")[0]
            if name not in name_to_obj:
                print(f"[ERROR] Объект {name} не найден")
                continue
            done = go_to_adjacent(env, name_to_obj[name]["positions"])
            if done:
                return True
        elif step.startswith("pick_up"):
            _, _, done, _ = env.step(env.actions.pickup_0)
            if done:
                return True
        elif step == "drop":
            for drop_action in [env.actions.drop_0, env.actions.drop_1, env.actions.drop_2]:
                _, _, done, _ = env.step(drop_action)
                time.sleep(0.05)
                if done:
                    return True
        elif step.startswith("toggle"):
            _, _, done, _ = env.step(env.actions.toggle)
            if done:
                return True
        else:
            print(f"[WARNING] Неизвестное действие: {step}")
        current_state = get_state(env)
    return False

# =========================
# ===== MAIN ==============
# =========================

def main():
    env = gym.make("MiniGrid-InstallingAPrinter-8x8-N2-v0")
    episode = 0

    while True:
        episode += 1
        print(f"\n{'='*60}\nЭПИЗОД {episode}\n{'='*60}")
        env.reset()
        mission = getattr(env, 'mission', 'Unknown mission')
        print(f"Миссия: {mission}")

        state = get_state(env)
        prompt = build_prompt(env, state)
        print("\n=== ПРОМПТ ДЛЯ LLM ===")
        print(prompt)

        try:
            response, _, _ = ask_llm(prompt)
            print("\n=== ОТВЕТ LLM ===")
            print(response)
            plan = extract_json(response)
            print("\n=== ПЛАН ДЕЙСТВИЙ ===")
            print(plan)
        except Exception as e:
            print(f"Ошибка при получении/парсинге плана: {e}")
            time.sleep(2)
            continue

        done = execute_plan(env, plan, state)

        if done:
            print("✅ МИССИЯ ВЫПОЛНЕНА!")
        else:
            print("❌ Миссия не выполнена (план исчерпан).")

        print("Перезапуск новой карты через 2 секунды...")
        time.sleep(2)

if __name__ == "__main__":
    main()