import os
import io
import sys
import time
import traceback
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import google.generativeai as genai

# ============================================================
# 1. CONFIGURE GEMINI
# ============================================================
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment (.env)")

genai.configure(api_key=API_KEY)

# Use stable model
model = genai.GenerativeModel("gemini-2.5-flash")

# ============================================================
# 2. DATASET MANAGER
# ============================================================
class DatasetManager:
    def __init__(self, folder="./datasets"):
        self.folder = folder
        self.datasets = self._load_all()

    def _load_all(self):
        dfs = {}

        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
            print(f"Created missing folder: {self.folder}")

        for fname in sorted(os.listdir(self.folder)):
            if fname.lower().endswith(".csv"):
                path = os.path.join(self.folder, fname)
                try:
                    df = pd.read_csv(path)
                    dfs[fname.lower()] = df
                except Exception as e:
                    print(f"Warning: failed to load {fname}: {e}")

        if not dfs:
            print("No datasets found! Creating dummy dataset.")
            dfs["dummy.csv"] = pd.DataFrame({"a": [10, 20], "b": [1, 2]})

        return dfs


dataset_manager = DatasetManager("./datasets")

# ============================================================
# 3. LLM WRAPPER
# ============================================================
class GeminiLLM:
    def __init__(self, model):
        self.model = model

    def generate_text(self, prompt: str) -> str:
        res = self.model.generate_content(
            prompt,
            generation_config={"temperature": 0.2}
        )
        return res.text


llm = GeminiLLM(model)

# ============================================================
# 4. AUTONOMOUS DATA SCIENCE AGENT
# ============================================================
class AutoDSAgent:
    def __init__(self, llm):
        self.llm = llm

    # ---------- Dataset selection ----------
    def choose_dataset_with_llm(self, query: str, datasets: dict) -> str:
        info = "\n".join([f"{name}: columns = {list(df.columns)}" for name, df in datasets.items()])

        prompt = f"""
You are a data science assistant.
User query:
\"\"\"{query}\"\"\"

Available datasets:
{info}

Pick ONLY the filename that best matches the query.
Return EXACT filename (first line only).
If none match, return "NONE".
"""

        response = self.llm.generate_text(prompt).strip().splitlines()[0].strip().lower()

        if response == "none" or response not in datasets:
            query_l = query.lower()
            for name in datasets:
                if name in query_l:
                    return name
            return list(datasets.keys())[0]

        return response

    # ---------- Plan ----------
    def generate_plan(self, query: str) -> str:
        prompt = f"""
Create a 6-10 step analysis plan for:
\"\"\"{query}\"\"\"
Do NOT include code. Just the plan.
"""
        return self.llm.generate_text(prompt)

    # ---------- Code generation ----------
    def generate_code(self, plan: str, df_head: pd.DataFrame, allowed_columns: list) -> str:
        cols = ", ".join(allowed_columns)

        prompt = f"""
You are a Python code generator.

PLAN:
{plan}

DATA PREVIEW:
{df_head.to_string()}

Generate RAW Python code:

RULES:
1. Start with: results = {{}}
2. Allowed libraries: pandas, numpy, sklearn, matplotlib.pyplot
3. Allowed columns: [{cols}]
4. MUST generate at least one plot and save it as PNG to results['plot_png'] using:
   buf = io.BytesIO()
   plt.savefig(buf, format='png')
   buf.seek(0)
   results['plot_png'] = buf.getvalue()
   plt.close()
5. Store metrics/statistics in results.
6. NO markdown fences.
7. NO print(), NO input().

Return ONLY the code.
"""

        code = self.llm.generate_text(prompt)
        return self._strip_code_fences(code)

    def _strip_code_fences(self, text: str) -> str:
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)

    # ---------- Execution with retries ----------
    def execute_with_retries(self, code: str, df: pd.DataFrame, max_retries: int = 2):
        current_code = code

        for attempt in range(max_retries + 1):
            exec_out = self._safe_exec(current_code, df)

            if exec_out["success"]:
                return {
                    "success": True,
                    "results": exec_out.get("results", {}),
                    "code_used": current_code,
                    "stdout": exec_out.get("stdout", "")
                }

            # Self-repair attempt
            if attempt < max_retries:
                print(f"Execution failed (attempt {attempt+1}/{max_retries}). Auto-fixing...")
                fix_prompt = f"""
Fix this Python code. It crashed.

ERROR:
{exec_out['traceback']}

BROKEN CODE:
{current_code}

Constraints:
- Allowed columns: {list(df.columns)}
- Must create results = {{}}
- Must save plot into results['plot_png']
- Return fixed RAW Python code ONLY.
"""
                repaired = self.llm.generate_text(fix_prompt)
                current_code = self._strip_code_fences(repaired)

        return {"success": False, "error": "Unable to repair code."}

    # ---------- Safe exec ----------
    def _safe_exec(self, code: str, df: pd.DataFrame):
        local_ns = {
            "df": df.copy(),
            "io": io,
            "plt": plt,
            "pd": pd
        }

        stdout_buf = io.StringIO()

        try:
            old = sys.stdout
            sys.stdout = stdout_buf
            exec(code, {}, local_ns)
            sys.stdout = old
            return {"success": True, "results": local_ns.get("results"), "stdout": stdout_buf.getvalue()}

        except Exception as e:
            sys.stdout = old
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
                "stdout": stdout_buf.getvalue()
            }

    # ---------- Report ----------
    def generate_report(self, plan: str, results: dict) -> str:
        safe_results = {k: v for k, v in results.items() if k != "plot_png"}

        prompt = f"""
Write a concise 6–10 sentence data science report.

PLAN:
{plan}

RESULTS:
{safe_results}

Return ONLY the report text.
"""
        return self.llm.generate_text(prompt)


# ============================================================
# 5. ARTIFACT SAVER
# ============================================================
def save_artifacts(query, code, results, report, base="./agent_outputs"):
    timestamp = int(time.time())
    path = os.path.join(base, f"run_{timestamp}")
    os.makedirs(path, exist_ok=True)

    print(f"[Artifact Saver] Saving to {path}")

    with open(os.path.join(path, "generated_code.py"), "w", encoding="utf-8") as f:
        f.write(code)

    if "plot_png" in results and isinstance(results["plot_png"], bytes):
        with open(os.path.join(path, "plot.png"), "wb") as f:
            f.write(results["plot_png"])
        del results["plot_png"]

    with open(os.path.join(path, "report_and_results.txt"), "w", encoding="utf-8") as f:
        f.write("User Query:\n" + query + "\n\n")
        f.write("Report:\n" + report + "\n\n")
        f.write("Results:\n")
        for k, v in results.items():
            f.write(f"{k}: {v}\n")


# ============================================================
# 6. MAIN APP LOOP
# ============================================================
def main():
    try:
        agent = AutoDSAgent(llm)

        print("Datasets available:", list(dataset_manager.datasets.keys()))
        query = input("Enter your task: ").strip()

        if not query:
            print("Empty query. Exiting.")
            return

        dataset_name = agent.choose_dataset_with_llm(query, dataset_manager.datasets)
        print("Dataset selected:", dataset_name)

        df = dataset_manager.datasets[dataset_name]

        plan = agent.generate_plan(query)
        print("\n=== PLAN ===\n", plan)

        code = agent.generate_code(plan, df.head(), list(df.columns))
        print("\n=== GENERATED CODE (Preview) ===\n", code[:200], "...\n")

        exec_result = agent.execute_with_retries(code, df)

        if exec_result["success"]:
            results = exec_result["results"]
            final_code = exec_result["code_used"]

            print("\n=== EXECUTION SUCCESS ===")
            print("Result keys:", list(results.keys()))

            report = agent.generate_report(plan, results)
            print("\n=== FINAL REPORT ===\n", report)

            save_artifacts(query, final_code, results, report)

        else:
            print("\n=== EXECUTION FAILED ===")
            print(exec_result["error"])

    except KeyboardInterrupt:
        print("\nCancelled by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
