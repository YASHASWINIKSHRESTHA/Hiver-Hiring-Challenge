"""
Builds the synthetic "past emails + sent replies" dataset used as the RAG
corpus for the reply generator.

WHY SYNTHETIC / TEMPLATED, NOT SCRAPED:
  - We do not have access to real, proprietary customer-support mailboxes,
    and scraping public inboxes would raise consent/privacy issues.
  - A templated generator lets us *guarantee* balanced coverage across
    support categories, sentiments, and entity types (order IDs, dates,
    amounts) — which is exactly the coverage the hallucination checker and
    evaluator need to be tested properly. A scraped dataset would be
    lopsided and much harder to reason about.
  - Every record is fully reproducible (fixed random seed) and inspectable
    — nothing here is an opaque black box.
  - See README.md ("1. The dataset") for the full rationale.

Run:  python data/build_dataset.py
Output: data/emails_dataset.jsonl  (~180 records)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 42
OUT_PATH = Path(__file__).parent / "emails_dataset.jsonl"

random.seed(SEED)

CUSTOMER_NAMES = [
    "Priya Nair", "Daniel Cho", "Amara Okafor", "Lucas Bergman", "Mei Lin",
    "Carlos Vega", "Fatima Siddiqui", "Noah Fischer", "Grace Adeyemi", "Ethan Brooks",
    "Sofia Marin", "Tariq Hassan", "Ingrid Solberg", "Ravi Kapoor", "Chloe Dubois",
    "Kenji Watanabe", "Isabella Rossi", "Omar El-Sayed", "Hannah Whitfield", "Diego Fernandez",
]

AGENT_NAMES = ["Aditi", "Marcus", "Lena", "Sam", "Priyanka", "Jordan"]

PRODUCTS = ["Hiver Shared Inbox", "Hiver Analytics", "Hiver Automations", "Hiver Mobile App"]
PLANS = ["Lite", "Pro", "Elite"]

DATES = [
    "March 3", "March 14", "April 2", "April 19", "May 6", "May 21",
    "June 1", "June 18", "July 2", "July 5", "January 9", "February 27",
]


def rand_order_id() -> str:
    return f"#HV-{random.randint(10000, 99999)}"


def rand_ticket_id() -> str:
    return f"TCK-{random.randint(1000, 9999)}"


def rand_amount() -> str:
    return f"${random.choice([19, 29, 49, 59, 79, 99, 149, 199])}"


def rand_days() -> int:
    return random.choice([2, 3, 4, 5, 7, 10, 14])


def slots() -> dict:
    return {
        "customer": random.choice(CUSTOMER_NAMES),
        "agent": random.choice(AGENT_NAMES),
        "product": random.choice(PRODUCTS),
        "plan": random.choice(PLANS),
        "order_id": rand_order_id(),
        "ticket_id": rand_ticket_id(),
        "amount": rand_amount(),
        "date": random.choice(DATES),
        "days": rand_days(),
        "error_code": random.choice(["ERR_SYNC_409", "ERR_AUTH_401", "ERR_TIMEOUT_504", "ERR_QUOTA_429"]),
    }


# Each category holds several (incoming_template, reply_template) pairs.
# Placeholders are filled from slots(). Reply templates are hand-written in
# a consistent, empathetic-but-efficient support voice so the RAG few-shot
# examples actually teach the model a coherent brand tone.
TEMPLATES = {
    "billing_refund": [
        (
            "Subject: Refund request for {product}\n\n"
            "Hi team,\n\nI was charged {amount} for {product} on {date} but I meant to cancel "
            "before renewal. Order reference {order_id}. Can I get this refunded?\n\nThanks,\n{customer}",
            "Hi {customer},\n\nThanks for flagging this, and sorry for the renewal mix-up. I've checked "
            "order {order_id} — since this is an annual plan charged on {date}, it falls within our "
            "30-day refund window, so I've submitted a full refund of {amount}. You should see it back "
            "on your original payment method within 5-7 business days.\n\nI've also switched off "
            "auto-renewal on your account so this doesn't happen again. Let me know if the refund "
            "doesn't land by early next week.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Overcharged on {plan} plan\n\n"
            "Hello, I think I was double billed {amount} this month for my {plan} plan. Ticket {ticket_id}. "
            "Can someone check?\n\n{customer}",
            "Hi {customer},\n\nThank you for reporting this — I want to get it fixed quickly. I've pulled "
            "up ticket {ticket_id} and I'm reviewing the two charges of {amount} against your {plan} plan "
            "billing history now. If this turns out to be a duplicate charge, it qualifies as a billing "
            "error and is fully refundable regardless of plan type.\n\nI'll follow up on this thread within "
            "24 business hours with the outcome.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Monthly plan refund?\n\n"
            "Hi, I'm on the monthly {plan} plan and want a refund for {amount} charged on {date}. "
            "I just don't have time to use it right now.\n\n{customer}",
            "Hi {customer},\n\nI understand, and I appreciate you reaching out. Monthly plans are "
            "non-refundable outside of billing errors, so I'm not able to refund the {amount} charge "
            "from {date} — but I can cancel your subscription right now so you're not billed again, and "
            "your access will continue through the end of this billing cycle at no extra cost.\n\nWould "
            "you like me to go ahead and cancel it for you?\n\nBest,\n{agent}",
        ),
    ],
    "technical_bug": [
        (
            "Subject: Sync error {error_code}\n\n"
            "Hi, {product} keeps throwing {error_code} when I try to sync my inbox. Started {days} days "
            "ago. Ticket {ticket_id}.\n\n{customer}",
            "Hi {customer},\n\nSorry for the disruption — I know a broken sync is disruptive to your "
            "workflow. {error_code} on ticket {ticket_id} usually points to a stale auth token between "
            "{product} and your mail provider. Could you try disconnecting and reconnecting the "
            "integration from Settings > Integrations? That resolves it in most cases.\n\nIf the error "
            "comes back after reconnecting, reply here and I'll escalate it to our infra team directly.\n\n"
            "Best,\n{agent}",
        ),
        (
            "Subject: {product} not loading\n\n"
            "Hey, {product} has been stuck on a loading screen for {days} days now on Chrome. Tried "
            "refreshing multiple times.\n\n{customer}",
            "Hi {customer},\n\nThanks for the details. A loading screen that persists for multiple days "
            "is unusual and not expected behaviour on our end. Could you try a hard refresh "
            "(Ctrl/Cmd+Shift+R) and, if that doesn't help, clear the site's local storage for {product}? "
            "That clears most stuck-session issues.\n\nIf it's still stuck afterward, send me a screenshot "
            "and I'll get our engineering team to look at your workspace directly.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Mobile app crashing\n\n"
            "The {product} mobile app crashes every time I open a conversation thread. iPhone user, "
            "started after the last update.\n\n{customer}",
            "Hi {customer},\n\nThanks for letting us know, and apologies for the crash. Our mobile app "
            "covers the core inbox and reply workflows but the most recent update can occasionally leave "
            "a corrupted local cache after upgrading. Could you try fully uninstalling and reinstalling "
            "the app? That clears the cache and resolves this for most users.\n\nIf it still crashes after "
            "a clean reinstall, let me know your iOS version and I'll file a bug with our mobile team.\n\n"
            "Best,\n{agent}",
        ),
    ],
    "account_access": [
        (
            "Subject: Locked out of my account\n\n"
            "Hi, I can't log in to {product} anymore, it says my password is wrong but I'm sure it's "
            "correct. Urgent, I need this for work.\n\n{customer}",
            "Hi {customer},\n\nI completely understand the urgency — let's get you back in. You can "
            "self-serve a password reset using the 'Forgot password' link on the login page; the reset "
            "link is valid for 60 minutes, so please use it fairly quickly once it arrives.\n\nIf you "
            "don't receive the reset email within a few minutes, check your spam folder, and if it's "
            "still not there, reply here and I'll manually trigger one from our side.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Enable 2FA\n\n"
            "Does {product} support two-factor authentication? Our security team is asking us to enable "
            "it account-wide.\n\n{customer}",
            "Hi {customer},\n\nGood news — two-factor authentication is available on all plans, including "
            "your current {plan} plan. As an Admin, you can enable it workspace-wide from Settings > "
            "Security, and require it for all members from the same screen.\n\nHappy to hop on a quick "
            "call if your security team needs documentation on our encryption or SOC 2 status as well.\n\n"
            "Best,\n{agent}",
        ),
        (
            "Subject: Add a new seat\n\n"
            "We just hired someone and need to add a seat to our {plan} plan. Who can do this?\n\n{customer}",
            "Hi {customer},\n\nCongrats on the new hire! Seats can only be added or removed by a "
            "workspace Admin, from Settings > Team. Once added, the new seat is billed pro-rata for the "
            "rest of your current billing cycle, so there's no wasted spend.\n\nIf you're not an Admin on "
            "the workspace, I'd recommend looping in whoever is — happy to also add the seat from our "
            "side if you'd prefer.\n\nBest,\n{agent}",
        ),
    ],
    "shipping_order_status": [
        (
            "Subject: Order {order_id} status\n\n"
            "Hi, can you tell me the status of my order {order_id}? It's been {days} days.\n\n{customer}",
            "Hi {customer},\n\nThanks for checking in. I've looked up order {order_id} and it's currently "
            "being processed — {days} days is within our normal handling window, but I'll flag it for "
            "priority handling given the wait so far.\n\nI'll follow up on this thread as soon as I have "
            "a confirmed update, and definitely within 24 business hours.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Wrong item in order {order_id}\n\n"
            "I received the wrong item for order {order_id}. This needs to be fixed asap.\n\n{customer}",
            "Hi {customer},\n\nI'm really sorry about that — that's on us, not you. I've flagged order "
            "{order_id} for a corrected replacement to be sent out, and you won't be charged again for "
            "the reshipment.\n\nYou're also welcome to keep or donate the incorrect item; no need to "
            "return it. I'll share tracking details as soon as the replacement ships.\n\nBest,\n{agent}",
        ),
    ],
    "feature_request": [
        (
            "Subject: Request for dark mode\n\n"
            "Any plans to add dark mode to {product}? Would love this for late-night work.\n\n{customer}",
            "Hi {customer},\n\nThanks for the suggestion — you're not the first to ask, and I've logged "
            "this as a feature request with our product team under your account so it's counted toward "
            "demand for it.\n\nI can't commit to a release date, but I'd recommend keeping an eye on our "
            "changelog for updates. Appreciate you taking the time to share this.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Can automations do X?\n\n"
            "Is there a way to set up an automation in {product} that reassigns a conversation after "
            "{days} days of no reply?\n\n{customer}",
            "Hi {customer},\n\nGreat question. That specific 'reassign after N days of inactivity' "
            "trigger isn't available yet — today automations can reassign based on keywords, mailbox, or "
            "tags, but not elapsed time.\n\nI've logged this as a feature request on your behalf. As a "
            "workaround in the meantime, a daily saved search for stale conversations can help you catch "
            "these manually. Let me know if you'd like help setting that up.\n\nBest,\n{agent}",
        ),
    ],
    "cancellation_downgrade": [
        (
            "Subject: Cancel my subscription\n\n"
            "I'd like to cancel my {plan} plan subscription for {product}. Please process this.\n\n{customer}",
            "Hi {customer},\n\nSorry to see you go. I've gone ahead and cancelled your {plan} plan — "
            "you'll keep full access through the end of your current billing cycle, and you won't be "
            "charged again after that.\n\nIf you have a minute, I'd love to hear what didn't work for "
            "you; it genuinely helps us improve. And if anything changes, you're always welcome back.\n\n"
            "Best,\n{agent}",
        ),
        (
            "Subject: Downgrade from Elite to Pro\n\n"
            "We want to downgrade from Elite to Pro starting next cycle. What happens to our automations?\n\n{customer}",
            "Hi {customer},\n\nHappy to help with the downgrade. One thing to flag: Pro allows up to 25 "
            "active automation rules, while Elite is unlimited. If you currently have more than 25 active "
            "rules, you'll need to disable the extras before the downgrade takes effect, otherwise the "
            "lowest-priority ones will be automatically paused.\n\nLet me know if you'd like a list of "
            "your current active rules so you can choose which to keep.\n\nBest,\n{agent}",
        ),
    ],
    "complaint_escalation": [
        (
            "Subject: Very unhappy with support delay\n\n"
            "This is the third time I'm writing about ticket {ticket_id} with no real resolution in "
            "{days} days. I'm considering cancelling.\n\n{customer}",
            "Hi {customer},\n\nI'm sorry — {days} days without resolution on ticket {ticket_id} is well "
            "outside the experience we aim to give you, and I understand the frustration. I'm escalating "
            "this to a team lead right now rather than leaving it in the standard queue.\n\nYou'll hear "
            "from a senior member of our team within 4 business hours with a concrete update, not just an "
            "acknowledgement. Thank you for your patience while we make this right.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Considering switching providers\n\n"
            "Honestly {product} has been unreliable lately and we're evaluating other tools. Can someone "
            "senior reach out?\n\n{customer}",
            "Hi {customer},\n\nThank you for the honesty — I'd rather hear this directly than lose you "
            "quietly. I've escalated your account to our customer success lead, who will reach out within "
            "4 business hours to understand exactly where we've fallen short and what it would take to "
            "fix it.\n\nWe genuinely value your business and want the chance to make this right.\n\n"
            "Best,\n{agent}",
        ),
    ],
    "general_inquiry": [
        (
            "Subject: Does {product} integrate with Slack?\n\n"
            "Quick question before we commit — does {product} integrate with Slack and Salesforce?\n\n{customer}",
            "Hi {customer},\n\nGreat question, and yes to both — {product} has native integrations for "
            "Slack and Salesforce, alongside Gmail, Outlook, and Shopify. Anything beyond that list is "
            "reachable through our public REST API.\n\nHappy to set up a short demo focused on those "
            "integrations if that would help with your evaluation.\n\nBest,\n{agent}",
        ),
        (
            "Subject: Free trial question\n\n"
            "Do you offer a free trial for {product} and does it need a credit card?\n\n{customer}",
            "Hi {customer},\n\nYes — new workspaces get a 7-day free trial of our Pro plan, and no credit "
            "card is required to start. You'll get a reminder before the trial ends so there are no "
            "surprise charges.\n\nLet me know if you'd like a walkthrough of any specific feature while "
            "you're trialling it.\n\nBest,\n{agent}",
        ),
        (
            "Subject: API rate limits\n\n"
            "What are the API rate limits for {product} on the {plan} plan? We're planning an integration.\n\n{customer}",
            "Hi {customer},\n\nFor the {plan} plan, our public API allows up to 120 requests per minute; "
            "that goes up to 600 requests per minute on Elite and Enterprise. If your integration expects "
            "to run consistently near that ceiling, Elite is worth considering.\n\nHappy to connect you "
            "with our API docs and a sandbox key if that helps your planning.\n\nBest,\n{agent}",
        ),
    ],
}

SENTIMENT_BY_CATEGORY = {
    "billing_refund": "frustrated",
    "technical_bug": "frustrated",
    "account_access": "urgent",
    "shipping_order_status": "neutral",
    "feature_request": "neutral",
    "cancellation_downgrade": "disappointed",
    "complaint_escalation": "angry",
    "general_inquiry": "curious",
}

# How many randomized slot-fills to generate per template. Kept modest so
# the corpus stays inspectable end-to-end, while still giving retrieval
# enough neighbours per category.
FILLS_PER_TEMPLATE = 6


def build() -> list[dict]:
    records = []
    rid = 1
    for category, pairs in TEMPLATES.items():
        for incoming_tpl, reply_tpl in pairs:
            for _ in range(FILLS_PER_TEMPLATE):
                s = slots()
                incoming = incoming_tpl.format(**s)
                reply = reply_tpl.format(**s)
                subject = incoming.split("\n", 1)[0].replace("Subject: ", "").strip()
                records.append(
                    {
                        "id": f"EM-{rid:04d}",
                        "category": category,
                        "subject": subject,
                        "incoming_email": incoming,
                        "sent_reply": reply,
                        "customer_name": s["customer"],
                        "agent_name": s["agent"],
                        "sentiment": SENTIMENT_BY_CATEGORY[category],
                        "tags": [category, s["product"].lower().replace(" ", "_")],
                    }
                )
                rid += 1
    random.shuffle(records)
    return records


def main() -> None:
    records = build()
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {OUT_PATH}")
    by_cat: dict[str, int] = {}
    for r in records:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    for cat, count in sorted(by_cat.items()):
        print(f"  {cat:<24} {count}")


if __name__ == "__main__":
    main()
