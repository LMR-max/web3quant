from __future__ import annotations
import argparse
import ast
import os
import sys
import random
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Any

# Setup path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from alphagen_style.dsl import OP_SPECS, WINDOW_CANDIDATES, ExprInfo, analyze_expr, eval_expr
from alphagen_style.evaluation import EvalConfig, TimeSplitConfig, evaluate_factor_panel, compute_reward, RewardConfig
from alphagen_style.holdout import (
    cap_recent_rows,
    split_panel_by_time,
    summarize_trials,
    trial_record,
    write_trial_log,
)
from alphagen_style.masking import Node, Call, Col, Scalar

# --- Evolutionary Core ---

class GeneticOptimizer:
    def __init__(self, columns: List[str], ops: List[str], max_depth: int = 3):
        self.columns = columns
        self.ops = ops
        self.max_depth = max_depth
        self.rng = random.Random(42)

    def to_tree(self, expr: str) -> Node:
        """Parse string expression to Node tree."""
        try:
            tree = ast.parse(expr, mode='eval')
            return self._ast_to_node(tree.body)  # type: ignore
        except Exception as e:
            raise ValueError(f"Failed to parse expr: {expr}") from e

    def _ast_to_node(self, n: ast.AST) -> Node:
        if isinstance(n, ast.Call):
            name = n.func.id  # type: ignore
            args = [self._ast_to_node(a) for a in n.args]
            return Call(name, args)
        elif isinstance(n, ast.Name):
            return Col(n.id)
        elif isinstance(n, ast.Constant):
            return Scalar(float(n.value))
        elif isinstance(n, ast.UnaryOp):
            # map -x to neg(x)
            if isinstance(n.op, ast.USub):
                return Call("neg", [self._ast_to_node(n.operand)])
            # map +x to x (skip)
            if isinstance(n.op, ast.UAdd):
                return self._ast_to_node(n.operand)
        elif isinstance(n, ast.BinOp):
            # map x+y to add(x,y)
            left = self._ast_to_node(n.left)
            right = self._ast_to_node(n.right)
            if isinstance(n.op, ast.Add): return Call("add", [left, right])
            if isinstance(n.op, ast.Sub): return Call("sub", [left, right])
            if isinstance(n.op, ast.Mult): return Call("mul", [left, right])
            if isinstance(n.op, ast.Div): return Call("div", [left, right])
        
        raise ValueError(f"Unsupported AST node: {n}")

    def mutate(self, node: Node, depth: int = 0, expected: str = "series") -> Node:
        """Randomly mutate a subtree, keeping window/scalar slots well-typed."""
        if expected == "window":
            if (
                isinstance(node, Scalar)
                and int(node.value) in WINDOW_CANDIDATES
                and self.rng.random() >= 0.3
            ):
                return node
            return Scalar(float(self.rng.choice(WINDOW_CANDIDATES)))

        if expected == "scalar":
            if isinstance(node, Scalar) and self.rng.random() >= 0.3:
                return node
            return self.constant_node()

        if self.rng.random() < 0.1:  # 10% chance to replace this node entirely
            return self.random_tree(max_depth=max(1, self.max_depth - depth), expected="series")

        if isinstance(node, Call):
            spec = OP_SPECS.get(node.name)
            new_args = []
            for i, arg in enumerate(node.args):
                if spec is not None and spec.window_arg == i:
                    new_args.append(self.mutate(arg, depth + 1, expected="window"))
                elif spec is not None and spec.arg_kinds[i] == "scalar":
                    new_args.append(self.mutate(arg, depth + 1, expected="scalar"))
                else:
                    new_args.append(self.mutate(arg, depth + 1, expected="series"))
            new_name = node.name
            if spec is not None and self.rng.random() < 0.2:
                candidates = [
                    op
                    for op, other in OP_SPECS.items()
                    if other.arg_kinds == spec.arg_kinds and other.window_arg == spec.window_arg
                ]
                if candidates:
                    new_name = self.rng.choice(candidates)
            return Call(new_name, new_args)

        elif isinstance(node, Col):
            if self.rng.random() < 0.3:
                return Col(self.rng.choice(self.columns))
            return node

        elif isinstance(node, Scalar):
            if self.rng.random() < 0.3:
                v = node.value
                if v in WINDOW_CANDIDATES:
                    return Scalar(float(self.rng.choice(WINDOW_CANDIDATES)))
                else:
                    return Scalar(v * self.rng.uniform(0.8, 1.2))
            return node

        return node
        
    def constant_node(self) -> Node:
        if self.rng.random() < 0.5:
             return Scalar(float(self.rng.choice([-2, -1, -0.5, 0.5, 1, 2])))
        return Scalar(float(self.rng.choice(WINDOW_CANDIDATES)))

    def random_tree(self, max_depth: int, expected: str = "series") -> Node:
        if expected == "window":
            return Scalar(float(self.rng.choice(WINDOW_CANDIDATES)))
        if expected == "scalar":
            return self.constant_node()

        if max_depth <= 0 or self.rng.random() < 0.3:
            # Terminal
            if self.rng.random() < 0.8:
                return Col(self.rng.choice(self.columns))
            else:
                return self.constant_node()
        
        # Function
        op = self.rng.choice(self.ops)
        spec = OP_SPECS[op]
        args = []
        for i, kind in enumerate(spec.arg_kinds):
            if spec.window_arg == i:
                args.append(Scalar(float(self.rng.choice(WINDOW_CANDIDATES))))
            elif kind == "scalar":
                args.append(self.constant_node())
            else:
                args.append(self.random_tree(max_depth - 1, expected="series"))
        return Call(op, args)

    def crossover(self, p1: Node, p2: Node) -> Node:
        """Swap subtrees."""
        # Simple crossover: use p1 as base, replace a random child with p2's random subtree
        # For simplicity, we just return a new mixed tree 
        # This implementation is a placeholder for full GP crossover
        if self.rng.random() < 0.5:
            return self.mutate(p1)
        return self.mutate(p2)

    def is_valid(self, node: Node) -> bool:
        expr = node.to_expr()
        try:
            info = analyze_expr(expr)
        except Exception:
            return False
        return all(col in self.columns for col in info.columns)


def _score_expr(df: pd.DataFrame, expr: str, reward_cfg: RewardConfig) -> Tuple[float, Optional[str]]:
    try:
        info = analyze_expr(expr)
        tmp = df.copy()
        tmp["alpha"] = eval_expr(expr, tmp)
        warmup = int(info.warmup_bars)
        tmp_eval = tmp.iloc[warmup:].copy() if warmup > 0 else tmp
        target_cols = ["ret_fwd_log"]
        if "ret_fwd_net_perp" in tmp_eval.columns:
            target_cols = ["ret_fwd_log", "ret_fwd_net_perp"]
        res = evaluate_factor_panel(
            tmp_eval,
            factor_col="alpha",
            target_cols=target_cols,
            cfg=EvalConfig(time=TimeSplitConfig(n_folds=3, embargo_bars=1)),
            trade_cfg=reward_cfg,
        )
        reward = compute_reward(res, cfg=reward_cfg)
        return float(reward["reward"]), None
    except Exception as e:
        return -999.0, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--input", required=True, help="Input expressions file (one per line)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--pop-size", type=int, default=50)
    ap.add_argument("--panel-rows", type=int, default=0, help="If >0, keep the most recent N rows before splitting")
    ap.add_argument("--lock-months", type=int, default=0, help="If >0 and the panel is long enough, lock the most recent N months")
    ap.add_argument("--use-abs-ic", action="store_true", help="Allow abs(IC) during selection (off by default)")
    ap.add_argument("--trials-log", default=None, help="JSONL path for every tried expression")
    args = ap.parse_args()

    # Load Panel
    df = pd.read_csv(args.panel)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")
    df = df.sort_index()
    df = cap_recent_rows(df, args.panel_rows if args.panel_rows else None)
    holdout = split_panel_by_time(df, lock_months=(args.lock_months or None))
    search_df = holdout.search
    print(
        f"Holdout split: train={holdout.meta['n_train']} val={holdout.meta['n_val']} "
        f"locked={holdout.meta['n_locked']} (search uses train+val only)"
    )
    
    # Feature columns
    exclude_prefix = ("ret_",)
    cols = [c for c in search_df.columns if c != "timestamp" and not c.startswith(exclude_prefix)]
    
    # Load Initial Population
    with open(args.input, "r") as f:
        exprs = [l.strip() for l in f if l.strip()]
    
    optimizer = GeneticOptimizer(columns=cols, ops=list(OP_SPECS.keys()))
    reward_cfg = RewardConfig(trade_dd_penalty=2.0, use_abs_ic=bool(args.use_abs_ic), min_n=min(800, max(50, len(search_df) // 4)))
    
    population = []
    trials: List[dict] = []
    for e in exprs:
        try:
            tree = optimizer.to_tree(e)
            if optimizer.is_valid(tree):
                population.append(tree)
            else:
                trials.append(trial_record(e, status="invalid_seed", error="failed DSL validation"))
        except Exception as ex:
            trials.append(trial_record(e, status="parse_error", error=str(ex)))

    if not population:
        # Fall back to a few simple seeds that exist on this panel.
        for col in cols[:5]:
            population.append(Col(col))
            
    # Evaluation function — search/validation only, never the locked tail.
    def evaluate(ind: Node) -> float:
        expr_str = ind.to_expr()
        if not optimizer.is_valid(ind):
            trials.append(trial_record(expr_str, status="invalid", reward=-999.0, error="invalid expression"))
            return -999.0
        score, err = _score_expr(search_df, expr_str, reward_cfg)
        if err:
            trials.append(trial_record(expr_str, status="error", reward=score, error=err))
        else:
            trials.append(trial_record(expr_str, status="ok", reward=score))
        return score

    print(f"Starting GP with population {len(population)} for {args.generations} gens...")
    
    scored: List[Tuple[float, Node]] = []
    for g in range(args.generations):
        # Evaluate
        scored = []
        for ind in population:
            s = evaluate(ind)
            scored.append((s, ind))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        print(f"Gen {g}: Best Reward {scored[0][0]:.4f} -> {scored[0][1].to_expr()}")
        
        # Select best
        parents = [s[1] for s in scored[:10]]
        
        # Next Gen
        next_gen = parents[:] # Elitism
        while len(next_gen) < args.pop_size:
            p = random.choice(parents)
            child = optimizer.mutate(p)
            if not optimizer.is_valid(child):
                child = optimizer.random_tree(optimizer.max_depth)
            next_gen.append(child)
        
        population = next_gen

    # Final locked evaluation of the best valid search candidate.
    best_expr = None
    if scored:
        for score, ind in scored:
            if optimizer.is_valid(ind) and score > -999:
                best_expr = ind.to_expr()
                break
    locked_reward = None
    if best_expr is not None and len(holdout.locked) > 20:
        locked_reward, locked_err = _score_expr(holdout.locked, best_expr, reward_cfg)
        trials.append(
            trial_record(
                best_expr,
                status="locked_eval" if locked_err is None else "locked_eval_error",
                reward=locked_reward,
                error=locked_err,
                extra={"segment": "locked"},
            )
        )
        print(f"Locked OOS reward for {best_expr}: {locked_reward}")
        
    # Save best valid expressions
    with open(args.output, "w") as f:
        written = 0
        source = [ind for _, ind in scored] if scored else population
        for ind in source:
            expr = ind.to_expr()
            if optimizer.is_valid(ind):
                f.write(expr + "\n")
                written += 1
        if written == 0:
            for ind in population:
                if optimizer.is_valid(ind):
                    f.write(ind.to_expr() + "\n")

    trials_path = args.trials_log or (os.path.splitext(args.output)[0] + ".trials.jsonl")
    write_trial_log(trials_path, trials)
    counts = summarize_trials(trials)
    print(f"Trials: {counts['n_trials']} (ok={counts['n_ok']}, failed={counts['n_failed']})")
    print(f"Wrote trials: {trials_path}")

if __name__ == "__main__":
    main()
