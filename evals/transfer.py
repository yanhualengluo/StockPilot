"""Independent evaluation of a proposed transfer, without changing its approval state."""


def audit(proposal, grade):
    capacity = max(0, proposal["source_available"] - proposal["source_safety"] - proposal["buffer"])
    shortage = max(0, proposal["target_safety"] - proposal["destination_available"] - proposal["incoming"])
    limit = proposal["limit"]
    qty = proposal["qty"]
    maximum = min(capacity, shortage, limit)
    valid = (
        proposal["source"] != proposal["target"]
        and 0 < qty <= maximum
        and proposal["capacity"] == capacity
        and proposal["shortage"] == shortage
    )
    return {
        "calculated_capacity": capacity,
        "calculated_shortage": shortage,
        "policy_limit": limit,
        "maximum": maximum,
        "suggested": qty,
        "remaining": max(0, shortage - qty),
        "constraints_satisfied": valid,
        "review_required": grade["score"] != int(valid),
        "judge": grade,
    }
