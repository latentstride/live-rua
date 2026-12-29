"""Mark unambiguous planner-generated terminal grasp approaches."""

from __future__ import annotations

import ast

TERMINAL_MARK = "liverua_terminal_approach"


def _direct_call(statement: ast.stmt) -> ast.Call | None:
    if not isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign)):
        return None
    value = statement.value
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id == "print" and len(value.args) == 1 and not value.keywords):
        value = value.args[0]
    return value if isinstance(value, ast.Call) else None


def _robot_call(call: ast.Call | None, name: str) -> bool:
    return (call is not None and isinstance(call.func, ast.Attribute) and call.func.attr == name
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "robot")


def _closes(call: ast.Call | None) -> bool:
    if not _robot_call(call, "gripper"):
        return False
    values = call.args if not call.keywords else [k.value for k in call.keywords if k.arg == "opening"]
    if len(values) != 1 or len(call.args) + len(call.keywords) != 1 or not isinstance(values[0], ast.Constant):
        return False
    value = values[0].value
    return value == "close" or (type(value) in (int, float) and 0 <= value <= 0.05)


def mark_terminal_approaches(code: str) -> str:
    """Carry metadata through the pinned proxy's grip parameter, with no actuator change."""
    try:
        cell = ast.parse(code)
    except SyntaxError:
        return code
    modified = False
    for before, after in zip(cell.body, cell.body[1:]):
        goto = _direct_call(before)
        if not _robot_call(goto, "goto") or not _closes(_direct_call(after)):
            continue
        xyz = goto.args[0] if len(goto.args) == 1 else next((k.value for k in goto.keywords if k.arg == "xyz"), None)
        if xyz is None or isinstance(xyz, ast.Starred) or (isinstance(xyz, ast.Constant) and xyz.value is None):
            continue
        if any(k.arg is None or k.arg in ("grip", "dry_run") for k in goto.keywords):
            continue
        goto.keywords.append(ast.keyword(arg="grip", value=ast.Tuple(
            elts=[ast.Constant(TERMINAL_MARK), ast.Constant(None)], ctx=ast.Load())))
        modified = True
    return ast.unparse(cell) if modified else code
