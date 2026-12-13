"""Upgrade 2: weak event-type labels from headline patterns. Only confident, unambiguous matches get a label;
everything else is left unlabeled (the model learns to generalize from the clear cases)."""
import re
EVENTS = {
    "earnings_beat":   r"\b(beats?|tops?|surpass(es)?|exceeds?)\b.{0,40}\b(estimates?|expectations|consensus|views?|eps|revenue|sales)\b|\beps\b.{0,25}\bbeats?\b",
    "earnings_miss":   r"\b(miss(es)?|misses|falls? short|below)\b.{0,40}\b(estimates?|expectations|consensus|views?|eps|revenue|sales)\b|\beps\b.{0,25}\bmiss(es)?\b",
    "guidance_up":     r"\b(raises?|lifts?|boosts?|hikes?|ups)\b.{0,30}\b(guidance|outlook|forecast)\b",
    "guidance_down":   r"\b(cuts?|lowers?|slashes|trims?|reduces?|withdraws?)\b.{0,30}\b(guidance|outlook|forecast)\b",
    "analyst_upgrade": r"\bupgrade[sd]?\b|\braises? (price )?target\b|\bprice target raised\b|\binitiates?\b.{0,30}\b(buy|outperform|overweight)\b",
    "analyst_downgrade": r"\bdowngrade[sd]?\b|\b(cuts?|lowers?) (price )?target\b|\bprice target (cut|lowered)\b",
    "m_and_a":         r"\b(to acquire|agrees? to (buy|acquire)|acquisition of|merger (with|agreement|deal)|to merge|takeover (bid|offer)|buyout|deal to (buy|acquire))\b",
    "share_offering":  r"\b(stock|share|equity|secondary) offering\b|\bprices? .{0,20}offering\b|\bat-the-market\b|\bconvertible (notes|senior)\b",
    "buyback_dividend": r"\b(buyback|repurchase|raises? (its )?dividend|special dividend|dividend (hike|increase))\b",
    "regulatory_legal": r"\b(sec (sues|charges|probe|lawsuit|settlement)|ftc|doj|antitrust|lawsuit|sues|probe|investigation|fined|settlement|fda (approv|reject|clear)\w*|recalls?)\b",
    "hack_exploit":    r"\b(hack(ed)?|hackers|exploit(?!ed)|security breach|funds? (stolen|drained)|drained)\b",
}
RX = {k: re.compile(v, re.I) for k, v in EVENTS.items()}
def event_label(headline):
    """Return the single matching event type, 'other' if nothing matches, or None if 2+ types match (ambiguous)."""
    hits = [k for k, rx in RX.items() if rx.search(headline)]
    if len(hits) == 1: return hits[0]
    if not hits: return "other"
    pairs = {frozenset(("earnings_beat", "guidance_up")): "earnings_beat", frozenset(("earnings_miss", "guidance_down")): "earnings_miss"}
    return pairs.get(frozenset(hits))
