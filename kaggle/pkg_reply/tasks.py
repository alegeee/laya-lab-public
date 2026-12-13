"""Multi-task question definitions (Jev/Laya style), shared by data building, training and evaluation."""
import datetime as dt
from zoneinfo import ZoneInfo
NY = ZoneInfo("America/New_York")
SENT = dict(t="choice", ins="What is the sentiment of this financial text for the asset it mentions?",
            crit={"bearish": None, "bullish": None, "neutral": None})
MOVE = dict(t="choice", ins="How large will the price move be, from just before this news to 30 minutes after the next market open, compared with the stock's normal move over the same period?",
            crit={"small": "smaller than a normal move", "medium": "one to two times a normal move", "large": "more than twice a normal move"})
EVENT_LABELS = ["earnings_beat", "earnings_miss", "guidance_up", "guidance_down", "analyst_upgrade", "analyst_downgrade",
                "m_and_a", "share_offering", "buyback_dividend", "regulatory_legal", "hack_exploit", "other"]
EVENT_DESC = {"earnings_beat": "results above estimates", "earnings_miss": "results below estimates", "guidance_up": "company raises its outlook",
              "guidance_down": "company cuts its outlook", "analyst_upgrade": "analyst upgrade or higher price target",
              "analyst_downgrade": "analyst downgrade or lower price target", "m_and_a": "merger or acquisition",
              "share_offering": "new shares or convertible debt offered", "buyback_dividend": "share buyback or dividend change",
              "regulatory_legal": "lawsuit, regulator, probe, approval or recall", "hack_exploit": "hack, exploit or security breach",
              "other": "none of the above"}
EVENT = dict(t="choice", ins="What type of corporate or market event does this headline report?", crit={k: EVENT_DESC[k] for k in EVENT_LABELS})
SST = dict(t="choice", ins="What is the sentiment of this movie review?", crit={"negative": None, "positive": None})
AG_LABELS = ["world", "sports", "business", "science and technology"]
AG = dict(t="choice", ins="What is the topic of this news article?", crit={k: None for k in AG_LABELS})
TOPIC_LABELS = ["analyst update", "fed and central banks", "company and product news", "treasuries and corporate debt", "dividend",
                "earnings", "energy and oil", "financials", "currencies", "general news and opinion", "gold, metals and materials", "ipo",
                "legal and regulation", "m&a and investments", "macro", "markets", "politics", "personnel change", "stock commentary", "stock movement"]
TOPIC = dict(t="choice", ins="What is the main topic of this financial news?", crit={k: None for k in TOPIC_LABELS})
OFFICIAL_LABELS = ["earnings_release", "management_change", "material_agreement", "agreement_terminated", "acquisition_completed",
                   "new_debt", "equity_sale", "restructuring", "shareholder_vote", "bylaws_change", "other"]
OFFICIAL_DESC = {"earnings_release": "quarterly or annual results", "management_change": "director or executive departs, is appointed or compensated",
                 "material_agreement": "company signs a major contract or merger agreement", "agreement_terminated": "a major agreement is terminated",
                 "acquisition_completed": "an acquisition or divestiture closes", "new_debt": "company takes on new debt or credit",
                 "equity_sale": "company sells or issues shares", "restructuring": "layoffs, exit or restructuring costs",
                 "shareholder_vote": "results of a shareholder meeting vote", "bylaws_change": "charter or bylaws amended", "other": "none of the above"}
OFFICIAL = dict(t="choice", ins="What corporate event does this company filing or press release report?", crit={k: OFFICIAL_DESC[k] for k in OFFICIAL_LABELS})
MESSAGE_LABELS = ["legitimate", "suspicious"]
MESSAGE = dict(t="choice", ins="Is this email or text message legitimate or suspicious?",
               crit={"legitimate": "a normal message from a real sender",
                     "suspicious": "spam or phishing: unwanted bulk advertising, or an attempt to get you to click, pay or give credentials or personal data"})
REPLY_LABELS = ["no_reply", "needs_reply"]
REPLY = dict(t="choice", ins="Does this email or message need a reply or an action from the person who received it?",
             crit={"no_reply": "only to read: information, notification, newsletter or a message that closes the conversation",
                   "needs_reply": "the sender asks a question, makes a request or expects an answer or an action"})
QUESTIONS = {"sentiment": SENT, "move": MOVE, "event": EVENT, "sst2": SST, "agnews": AG, "topic": TOPIC, "official": OFFICIAL, "message": MESSAGE, "reply": REPLY}

def timing(iso_t):
    """When the news came out relative to the US session (known at publication time, no look-ahead)."""
    l = dt.datetime.fromisoformat(iso_t.replace("Z", "+00:00")).astimezone(NY); m = l.hour * 60 + l.minute
    if l.weekday() >= 5: return "weekend"
    return "pre-market" if m < 570 else "after the close" if m >= 960 else "during market hours"

def move_state(sym, iso_t, text):
    return f"Stock: {sym}. Published: {timing(iso_t)}. News: {text}"
