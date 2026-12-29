"""按整单最坏剩余行数选择问题。每个回答独立标明商品和属性。"""
from collections import Counter, defaultdict
from itertools import combinations


def _validate(tables, fields, budget, required):
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(tables, list) or not tables or not isinstance(fields, list) or len(tables) != len(fields):
        raise ValueError("need one field list per item and at least one item")
    if isinstance(required, (str, bytes, dict)):
        raise ValueError("required must contain item indices")
    try:
        indices = tuple(required)
    except TypeError as error:
        raise ValueError("required must contain item indices") from error
    if any(type(i) is not int or not 0 <= i < len(tables) for i in indices):
        raise ValueError("invalid required item index")
    must = set(indices)
    if len(must) > budget:
        raise ValueError("budget cannot cover all required items")
    for i, (table, keys) in enumerate(zip(tables, fields)):
        if not isinstance(table, list) or not table:
            raise ValueError("each item needs a nonempty row list")
        if (not isinstance(keys, list) or any(not isinstance(k, str) for k in keys)
                or len(keys) != len(set(keys))):
            raise ValueError("each item needs a list of distinct field names")
        if i in must and not keys:
            raise ValueError("required item has no question")
        needed = set(keys)
        for row in table:
            if (not isinstance(row, dict) or not needed.issubset(row) or
                    any(not isinstance(k, str) or not isinstance(v, str) for k, v in row.items())):
                raise ValueError("each row must assign a string to every candidate field")
    return must


def _options(rows, keys, budget, required):
    """保存每一子集，便于最优值确定后按原始下标决胜。"""
    full, options = {}, []
    for size in range(min(len(keys), budget) + 1):
        for ix in combinations(range(len(keys)), size):
            groups = Counter(tuple(row[keys[j]] for j in ix) for row in rows)
            complete = full[ix] = max(groups.values())
            if not ix and required:
                continue
            worst = max((full[ix[:j] + ix[j+1:]] for j in range(size)), default=complete)
            options.append((ix, (complete, worst)))
    # 等总成本时，更早商品多选一个字段优先于把该名额留给更晚的商品。
    return sorted(options, key=lambda option: option[0] + (len(keys),))


def _combine(left, right):
    full, worst = left
    m0, m1 = right
    return full * m0, max(worst * m0, full * m1)


def _frontier(pairs):
    """同成本按全答残余递增，只保留漏答残余严格下降的点。"""
    kept = []
    for point in sorted(pairs):
        if not kept or point[1] < kept[-1][1]:
            kept.append(point)
    return kept


def _extend(tail, options, budget):
    local = defaultdict(set)
    for ix, point in options:
        local[len(ix)].add(point)
    pending = defaultdict(set)
    for size, points in local.items():
        frontier = _frontier(points)
        for spent, states in tail.items():
            if size + spent <= budget:
                pending[size + spent].update(_combine(p, q) for p in frontier for q in states)
    return {cost: _frontier(points) for cost, points in pending.items()}


def design(tables, fields, budget, required=()):
    """最小化 (至多漏答一项的最坏残余, 全答最坏残余, 字段数, 所选下标对序列)。

    tables[i] 的每行计作一个候选。fields[i] 给出可询问字段的顺序。
    required 中每件至少询问一项。整单候选域是局部域的笛卡尔积。
    """
    must = _validate(tables, fields, budget, required)
    n = len(tables)
    limit = min(budget, sum(map(len, fields)))
    choices = [_options(rows, keys, limit, i in must)
               for i, (rows, keys) in enumerate(zip(tables, fields))]
    # 逆序处理商品，前缀恰好是原顺序的后缀，可直接服务于决胜回溯。
    layers = [None] * (n + 1)
    layers[n] = {0: [(1, 1)]}
    for i in reversed(range(n)):
        layers[i] = _extend(layers[i+1], choices[i], limit)
    worst, complete, cost = min((w, f, c) for c, points in layers[0].items() for f, w in points)

    selected, spent, prefix = [], 0, (1, 1)
    for i, options in enumerate(choices):
        for ix, point in options:
            left = cost - spent - len(ix)
            next_prefix = _combine(prefix, point)
            if any(_combine(next_prefix, q) == (complete, worst) for q in layers[i+1].get(left, ())):
                selected.append([fields[i][j] for j in ix])
                spent += len(ix)
                prefix = next_prefix
                break
        else:
            raise RuntimeError("inconsistent optimal frontier")
    return dict(selected=selected, worst=worst, complete=complete, cost=cost)
