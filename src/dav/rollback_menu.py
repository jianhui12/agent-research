"""One remaining transaction on the old graph after a rollback."""
import math
import networkx as nx


class RollbackMenu:
    """Compile feasible successful actions once per root.

    Rollback keeps artifact versions and verification evidence but exposes
    operation results. Only terminal actions can use the shortcut below.
    """
    def __init__(self, planner, root, templates):
        self.planner = planner
        self.menu = {}
        self.losses = {}
        g = root.graph
        for op in templates:
            if op.candidate is None or not op.p_commit:
                # More operation evidence cannot make an impossible path
                # possible; the remaining budget cannot increase.
                continue
            v = op.version_id
            active = {v} | {w for w in g.get_affected_nodes(v)
                            if root.current_version_id(g.versions[w].node_id) == w}
            sub = g.graph.subgraph(active)
            steps = []
            for w in nx.lexicographical_topological_sort(sub):
                a = g.versions[w]
                replay = w != v or (a.metadata.get("repair_mode") == "replay"
                                    and g.graph.in_degree(w)>0)
                kind = "recompute" if replay else "repair"
                p = a.recompute_success_prob if replay else a.repair_success_prob
                cost = a.recompute_cost if replay else a.repair_cost
                # Shared ancestors pay and succeed only once.
                steps.append((w, (kind, w), p, cost, tuple(sorted(nx.ancestors(sub,w)))))
            self.menu[v] = op.candidate, steps

    def prices(self, remaining, evidence):
        """(source, probability of commit, expected spend) for a last action.

        Exclude impossible commits: rollback with no later recovery can only
        add nonnegative cost. Test success-path affordability in engine order.
        """
        for v, (_, steps) in self.menu.items():
            left, probs, spent = remaining, {}, []
            for w, event, prior, cost, ancestors in steps:
                p = float(evidence.get(event, prior))
                if not p or cost > left:
                    break
                left -= cost
                probs[w] = p
                spent.append(cost * math.prod(probs[j] for j in ancestors))
            else:
                yield v, math.prod(probs.values()), math.fsum(spent)

    def best(self, prices, observations, loss):
        p = self.planner
        key = tuple(sorted(observations.items()))
        best, action = loss, None
        for v, pc, spent in prices:
            p._visit()
            if (v,key) not in self.losses:
                graph_state = self.menu[v][0]
                self.losses[v,key] = p._loss(graph_state, p._belief(graph_state.graph, observations))
            q = loss + p.config.lambda_r*spent + pc*(self.losses[v,key]-loss)
            if q < best - 1e-12:
                best, action = q, v
        return best, action
