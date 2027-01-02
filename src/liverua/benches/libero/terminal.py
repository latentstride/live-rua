"""Mark the last approach on a planner path that can execute a close."""

from __future__ import annotations

import ast

TERMINAL_MARK = "liverua_terminal_approach"
_MOTION = {"goto", "gripper", "close_gripper", "open_gripper", "arc", "push_arc", "home", "wait"}


def _robot_method(call: ast.Call) -> str | None:
    fn = call.func
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "robot":
        return fn.attr
    return None


def _direct_call(statement: ast.stmt) -> ast.Call | None:
    if not isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign)):
        return None
    value = statement.value
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id == "print" and len(value.args) == 1 and not value.keywords):
        value = value.args[0]
    return value if isinstance(value, ast.Call) else None


def _keyword(call: ast.Call, name: str) -> ast.keyword | None:
    return next((keyword for keyword in call.keywords if keyword.arg == name), None)


def _closing_value(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and (
        isinstance(node.value, str) and node.value.casefold() == "close"
        or type(node.value) in (int, float) and 0 <= node.value <= 0.05
    )


def _approach(call: ast.Call) -> bool:
    dry_run, grip = _keyword(call, "dry_run"), _keyword(call, "grip")
    return (not any(k.arg is None for k in call.keywords)
            and (dry_run is None or isinstance(dry_run.value, ast.Constant) and not dry_run.value.value)
            and (grip is None or not _closing_value(grip.value)))


def unpack_terminal(grip):
    if isinstance(grip, tuple) and len(grip) == 2 and grip[0] == TERMINAL_MARK:
        return True, grip[1]
    return False, grip


def _scan(body: list[ast.stmt], candidates: set[ast.Call], marked: set[ast.Call]) -> set[ast.Call]:
    for statement in body:
        if isinstance(statement, ast.If):
            candidates = _scan(statement.body, candidates, marked) | _scan(statement.orelse, candidates, marked)
            continue
        call = _direct_call(statement)
        method = _robot_method(call) if call is not None else None
        if method == "goto":
            # A reachability query does not replace the preceding physical move.
            dry = _keyword(call, "dry_run")
            if not (dry and isinstance(dry.value, ast.Constant) and dry.value.value):
                candidates = {call} if _approach(call) else set()
        elif method in _MOTION:
            opening = _keyword(call, "opening")
            args = call.args or ([opening.value] if opening else [])
            if method == "close_gripper" or (method == "gripper" and len(args) == 1 and _closing_value(args[0])):
                marked.update(candidates)
            candidates = set()
        elif any(isinstance(node, ast.Call) and _robot_method(node) in _MOTION for node in ast.walk(statement)):
            # A motion hidden in an unsupported construct can supersede this candidate.
            candidates = set()
    return candidates


def mark_terminal_approaches(code: str) -> str:
    """Carry metadata through the pinned proxy while preserving the requested grip."""
    try:
        cell = ast.parse(code)
    except SyntaxError:
        return code
    marked: set[ast.Call] = set()
    _scan(cell.body, set(), marked)
    modified = False
    for call in ast.walk(cell):
        if not isinstance(call, ast.Call):
            continue
        if _robot_method(call) == "close_gripper" and not call.args and not call.keywords:
            call.func.attr = "gripper"
            call.args = [ast.Constant("close")]
            modified = True
        if call not in marked:
            continue
        grip = _keyword(call, "grip")
        if grip is None:
            grip = ast.keyword(arg="grip", value=ast.Constant(None))
            call.keywords.append(grip)
        if (isinstance(grip.value, ast.Tuple) and len(grip.value.elts) == 2
                and isinstance(grip.value.elts[0], ast.Constant) and grip.value.elts[0].value == TERMINAL_MARK):
            continue
        grip.value = ast.Tuple(elts=[ast.Constant(TERMINAL_MARK), grip.value], ctx=ast.Load())
        modified = True
    return ast.unparse(cell) if modified else code
