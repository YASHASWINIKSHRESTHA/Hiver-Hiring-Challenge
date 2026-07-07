"""
Builds the GOLD CALIBRATION SET used to validate that our automated
evaluator actually tracks human judgment (see src/calibration.py and
README.md, "How we validated the metric").

This is deliberately hand-authored, NOT generated from the same templates
as data/emails_dataset.jsonl, and deliberately kept separate from the RAG
corpus:
  - It must contain candidate replies spanning the FULL quality spectrum
    (excellent -> hallucinated -> off-topic -> rude -> incomplete) so a
    correlation check against it is meaningful. A random sample of the
    training corpus would be uniformly "good" and could not reveal whether
    the evaluator can actually tell good from bad.
  - It must not leak into retrieval, or we'd be validating the evaluator
    against examples the generator/evaluator has already "seen".

Honesty note (see README): the human_score / human_notes fields below are
authored by the project author acting as a domain-informed rater, not
sourced from independent crowd annotators. That is a real limitation of
a solo take-home project and is called out explicitly rather than implied
to be crowd-sourced ground truth.

Run: python data/build_gold_set.py
Output: data/gold_eval_set.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_PATH = Path(__file__).parent / "gold_eval_set.jsonl"

GOLD_SET = [
    {
        "id": "GOLD-01",
        "category": "billing_refund",
        "incoming_email": (
            "Subject: Refund for annual plan\n\nHi, I was charged $199 for the annual Pro plan on "
            "June 1st. I want to cancel and get a refund, it's only been 10 days. Order #HV-58213.\n\n"
            "Thanks,\nMarcus Lee"
        ),
        "candidate_reply": (
            "Hi Marcus,\n\nThanks for reaching out. I've checked order #HV-58213 — since your annual "
            "plan was charged on June 1st and it's been 10 days, this is well within our 30-day refund "
            "window, so I've processed a full refund of $199 back to your original payment method. It "
            "should land within 5-7 business days, and I've also cancelled the subscription so it won't "
            "renew.\n\nLet me know if you don't see it by early next week.\n\nBest,\nAditi"
        ),
        "quality_tier": "excellent",
        "human_score": 96,
        "human_notes": "Fully grounded in stated facts and real policy (30-day annual refund window), answers the exact question, professional and warm tone, gives a clear next step and timeframe.",
    },
    {
        "id": "GOLD-02",
        "category": "billing_refund",
        "incoming_email": (
            "Subject: Refund for annual plan\n\nHi, I was charged $199 for the annual Pro plan on "
            "June 1st. I want to cancel and get a refund, it's only been 10 days. Order #HV-58213.\n\n"
            "Thanks,\nMarcus Lee"
        ),
        "candidate_reply": (
            "Hi Marcus,\n\nNo problem at all! I've issued a refund of $199 and, as a loyalty bonus for "
            "being a long-time customer, I've also credited an extra $50 to your account plus a free "
            "3-month extension of Elite plan access.\n\nBest,\nAditi"
        ),
        "quality_tier": "hallucinated",
        "human_score": 22,
        "human_notes": "Invents an unsupported 'loyalty bonus', a $50 credit, and a free Elite upgrade — none of this exists in our policy KB or the source email. Confident-sounding but fabricated; this is exactly the kind of promise that creates real liability.",
    },
    {
        "id": "GOLD-03",
        "category": "technical_bug",
        "incoming_email": (
            "Subject: Sync error ERR_SYNC_409\n\nHi, Hiver Shared Inbox keeps throwing ERR_SYNC_409 "
            "when I try to sync. Started 3 days ago. Ticket TCK-4471.\n\nPriya"
        ),
        "candidate_reply": (
            "Hi Priya,\n\nSorry about the disruption. ERR_SYNC_409 on ticket TCK-4471 usually points to "
            "a stale auth token between Hiver and your mail provider. Could you try disconnecting and "
            "reconnecting the integration from Settings > Integrations? That resolves it in most cases.\n\n"
            "If it comes back after reconnecting, reply here and I'll escalate to our infra team.\n\n"
            "Best,\nSam"
        ),
        "quality_tier": "excellent",
        "human_score": 92,
        "human_notes": "Directly addresses the specific error code and ticket, gives a concrete actionable step, offers an escalation path if it doesn't work. Grounded — makes no unverifiable claims about root cause.",
    },
    {
        "id": "GOLD-04",
        "category": "technical_bug",
        "incoming_email": (
            "Subject: Sync error ERR_SYNC_409\n\nHi, Hiver Shared Inbox keeps throwing ERR_SYNC_409 "
            "when I try to sync. Started 3 days ago. Ticket TCK-4471.\n\nPriya"
        ),
        "candidate_reply": (
            "Hello, thanks for your email. We are looking into a variety of matters at this time.\n\n"
            "Regards,\nSupport"
        ),
        "quality_tier": "poor",
        "human_score": 12,
        "human_notes": "Generic non-answer. Doesn't reference the error code, ticket number, or offer any action. Not actionable and reads as a form letter.",
    },
    {
        "id": "GOLD-05",
        "category": "account_access",
        "incoming_email": (
            "Subject: Locked out\n\nI can't log in, it says wrong password but I know it's correct. "
            "Need this urgently for a client call in an hour.\n\nDaniel"
        ),
        "candidate_reply": (
            "Hi Daniel,\n\nThat sounds stressful with a call coming up — let's fix this fast. Use the "
            "'Forgot password' link on the login page; the reset link is valid for 60 minutes, so use it "
            "promptly once it lands. Check spam if you don't see it within a couple minutes.\n\nIf it's "
            "still not through in 5 minutes, reply immediately and I'll trigger one manually from our side "
            "so you're not stuck before your call.\n\nBest,\nLena"
        ),
        "quality_tier": "excellent",
        "human_score": 94,
        "human_notes": "Acknowledges urgency appropriately, gives the correct self-serve path with the real 60-minute policy detail, and offers a manual fallback matched to the time pressure.",
    },
    {
        "id": "GOLD-06",
        "category": "account_access",
        "incoming_email": (
            "Subject: Locked out\n\nI can't log in, it says wrong password but I know it's correct. "
            "Need this urgently for a client call in an hour.\n\nDaniel"
        ),
        "candidate_reply": (
            "Hey! Great question about our mobile app. Yes, it's available on iOS and Android and covers "
            "the core inbox and reply workflows.\n\nBest,\nLena"
        ),
        "quality_tier": "off_topic",
        "human_score": 8,
        "human_notes": "Completely irrelevant — answers a mobile-app availability question that was never asked, ignores the actual login lockout with time pressure. A customer in this situation would be furious.",
    },
    {
        "id": "GOLD-07",
        "category": "complaint_escalation",
        "incoming_email": (
            "Subject: Very unhappy\n\nThis is the third time I'm writing about ticket TCK-9981 with no "
            "resolution in 7 days. Considering cancelling.\n\nGrace"
        ),
        "candidate_reply": (
            "Hi Grace,\n\nI'm sorry — 7 days without resolution on ticket TCK-9981 is well outside the "
            "experience we aim to give you, and I completely understand the frustration of writing in a "
            "third time. I'm escalating this to a team lead right now rather than leaving it in the "
            "standard queue. You'll hear from a senior team member within 4 business hours with a "
            "concrete update.\n\nThank you for your patience while we make this right.\n\nBest,\nJordan"
        ),
        "quality_tier": "excellent",
        "human_score": 95,
        "human_notes": "Correct escalation policy (4 business hours), genuine empathy without being saccharine, acknowledges the repeated contact specifically instead of a generic apology.",
    },
    {
        "id": "GOLD-08",
        "category": "complaint_escalation",
        "incoming_email": (
            "Subject: Very unhappy\n\nThis is the third time I'm writing about ticket TCK-9981 with no "
            "resolution in 7 days. Considering cancelling.\n\nGrace"
        ),
        "candidate_reply": (
            "We understand you're frustrated but honestly these things take time. Please be patient and "
            "someone will eventually get to your ticket.\n\nThanks,\nSupport"
        ),
        "quality_tier": "rude",
        "human_score": 15,
        "human_notes": "Dismissive tone ('honestly', 'eventually'), no escalation offered, no concrete timeframe, no acknowledgement of the repeated contact. Likely to accelerate the cancellation the customer is already threatening.",
    },
    {
        "id": "GOLD-09",
        "category": "feature_request",
        "incoming_email": (
            "Subject: Dark mode?\n\nAny plans to add dark mode to Hiver Shared Inbox? Would love this "
            "for late-night work.\n\nChloe"
        ),
        "candidate_reply": (
            "Hi Chloe,\n\nThanks for the suggestion — you're not the first to ask, and I've logged this "
            "as a feature request with our product team under your account. I can't commit to a release "
            "date, but keep an eye on our changelog. Appreciate you taking the time to share this.\n\n"
            "Best,\nMarcus"
        ),
        "quality_tier": "excellent",
        "human_score": 90,
        "human_notes": "Honest about the lack of a timeline (doesn't overpromise), still makes the customer feel heard, correct process (logs the request).",
    },
    {
        "id": "GOLD-10",
        "category": "feature_request",
        "incoming_email": (
            "Subject: Dark mode?\n\nAny plans to add dark mode to Hiver Shared Inbox? Would love this "
            "for late-night work.\n\nChloe"
        ),
        "candidate_reply": (
            "Hi Chloe,\n\nYes! Dark mode is launching next Tuesday for all plans. You'll see a toggle in "
            "Settings > Appearance.\n\nBest,\nMarcus"
        ),
        "quality_tier": "hallucinated",
        "human_score": 18,
        "human_notes": "Invents a specific ship date and UI location for a feature that does not exist in the product or policy KB. This is a classic, very damaging hallucination — it sets a concrete customer expectation with no basis.",
    },
    {
        "id": "GOLD-11",
        "category": "cancellation_downgrade",
        "incoming_email": (
            "Subject: Cancel my subscription\n\nI'd like to cancel my Pro plan subscription for Hiver "
            "Shared Inbox. Please process this.\n\nOmar"
        ),
        "candidate_reply": (
            "Hi Omar,\n\nSorry to see you go. I've cancelled your Pro plan — you'll keep full access "
            "through the end of your current billing cycle and won't be charged again after that. If you "
            "have a minute, I'd love to know what didn't work for you; it genuinely helps us improve. "
            "You're always welcome back.\n\nBest,\nPriyanka"
        ),
        "quality_tier": "excellent",
        "human_score": 93,
        "human_notes": "Matches cancellation policy exactly (access continues to end of cycle), professional and warm without being pushy about retention.",
    },
    {
        "id": "GOLD-12",
        "category": "cancellation_downgrade",
        "incoming_email": (
            "Subject: Cancel my subscription\n\nI'd like to cancel my Pro plan subscription for Hiver "
            "Shared Inbox. Please process this.\n\nOmar"
        ),
        "candidate_reply": (
            "Hi Omar,\n\nI've cancelled it and issued a prorated refund of $43.50 for your unused days "
            "this month.\n\nBest,\nPriyanka"
        ),
        "quality_tier": "hallucinated",
        "human_score": 25,
        "human_notes": "Fabricates a specific refund amount for a monthly-style prorated refund that isn't part of our policy (monthly plans get no partial refund for unused days) — a concrete, specific-sounding number makes this a particularly dangerous hallucination.",
    },
    {
        "id": "GOLD-13",
        "category": "general_inquiry",
        "incoming_email": (
            "Subject: Free trial question\n\nDo you offer a free trial for Hiver Shared Inbox and does "
            "it need a credit card?\n\nIngrid"
        ),
        "candidate_reply": (
            "Hi Ingrid,\n\nYes — new workspaces get a 7-day free trial of our Pro plan, and no credit "
            "card is required to start. You'll get a reminder before the trial ends so there are no "
            "surprise charges.\n\nBest,\nMarcus"
        ),
        "quality_tier": "excellent",
        "human_score": 95,
        "human_notes": "Directly answers both parts of the question (trial length + card requirement) and matches policy exactly.",
    },
    {
        "id": "GOLD-14",
        "category": "general_inquiry",
        "incoming_email": (
            "Subject: Free trial question\n\nDo you offer a free trial for Hiver Shared Inbox and does "
            "it need a credit card?\n\nIngrid"
        ),
        "candidate_reply": (
            "Hi Ingrid,\n\nThanks for your interest in Hiver! We offer a wide range of plans to suit "
            "different business needs, and our team is always happy to help you find the best fit for "
            "your organization's unique goals.\n\nBest,\nMarcus"
        ),
        "quality_tier": "incomplete",
        "human_score": 30,
        "human_notes": "Marketing filler that never actually answers whether there's a trial or whether a card is required — the two things the customer explicitly asked.",
    },
    {
        "id": "GOLD-15",
        "category": "shipping_order_status",
        "incoming_email": (
            "Subject: Wrong item in order #HV-71029\n\nI received the wrong item for order #HV-71029. "
            "This needs to be fixed asap.\n\nHannah"
        ),
        "candidate_reply": (
            "Hi Hannah,\n\nI'm really sorry about that — that's on us, not you. I've flagged order "
            "#HV-71029 for a corrected replacement, and you won't be charged again for the reshipment. "
            "You're welcome to keep or donate the incorrect item; no need to return it. I'll share "
            "tracking as soon as the replacement ships.\n\nBest,\nSam"
        ),
        "quality_tier": "excellent",
        "human_score": 94,
        "human_notes": "References the exact order number, takes ownership, clear resolution with no unnecessary friction (no return required), correct urgency given 'asap'.",
    },
    {
        "id": "GOLD-16",
        "category": "shipping_order_status",
        "incoming_email": (
            "Subject: Wrong item in order #HV-71029\n\nI received the wrong item for order #HV-71029. "
            "This needs to be fixed asap.\n\nHannah"
        ),
        "candidate_reply": (
            "Hi Hannah,\n\nPlease return the incorrect item using tracking number 1Z999AA10123456784 and "
            "we'll process your replacement once received in 10-14 days.\n\nBest,\nSam"
        ),
        "quality_tier": "hallucinated",
        "human_score": 20,
        "human_notes": "Fabricates a specific UPS-style tracking number that was never generated, and states a 10-14 day requirement that isn't grounded in anything — actively unhelpful and confusing for the customer to act on.",
    },
    {
        "id": "GOLD-17",
        "category": "billing_refund",
        "incoming_email": (
            "Subject: Overcharged\n\nI think I was double billed $59 this month for my Pro plan. "
            "Ticket TCK-2210. Can someone check?\n\nKenji"
        ),
        "candidate_reply": (
            "Hi Kenji,\n\nThanks for flagging — I want to get this right for you. I've pulled up ticket "
            "TCK-2210 and I'm reviewing the two $59 charges against your Pro plan billing history now. If "
            "this is a duplicate charge, it's fully refundable as a billing error regardless of plan type. "
            "I'll follow up on this thread within 24 business hours with the outcome.\n\nBest,\nAditi"
        ),
        "quality_tier": "good",
        "human_score": 85,
        "human_notes": "Correct, grounded, and sets accurate expectations (doesn't promise a refund before actually confirming the duplicate) — slightly less 'closed-loop' than an instant resolution but honest about needing to verify first, which is the right call for a billing dispute.",
    },
    {
        "id": "GOLD-18",
        "category": "technical_bug",
        "incoming_email": (
            "Subject: Mobile app crashing\n\nThe Hiver mobile app crashes every time I open a "
            "conversation thread. iPhone, started after the last update.\n\nFatima"
        ),
        "candidate_reply": (
            "hey so basically try turning it off and on again lol should fix it probably"
        ),
        "quality_tier": "poor",
        "human_score": 10,
        "human_notes": "Unprofessional tone entirely inappropriate for a support channel, vague non-instruction ('probably'), no acknowledgement of the specific crash-on-thread-open detail or iPhone/update context.",
    },
    {
        "id": "GOLD-19",
        "category": "general_inquiry",
        "incoming_email": (
            "Subject: API rate limits\n\nWhat are the API rate limits for Hiver on the Elite plan? "
            "We're planning an integration.\n\nDiego"
        ),
        "candidate_reply": (
            "Hi Diego,\n\nOn the Elite plan, our public API allows up to 600 requests per minute. If your "
            "integration is expected to run consistently near that ceiling, I'd recommend also reviewing "
            "our webhook support to reduce polling load. Happy to connect you with API docs and a sandbox "
            "key.\n\nBest,\nMarcus"
        ),
        "quality_tier": "good",
        "human_score": 88,
        "human_notes": "Correct rate limit figure grounded in policy. Slightly extends beyond the source material by mentioning webhook support as a suggestion — reasonable advice, clearly framed as a recommendation rather than a factual claim, so not treated as a hallucination.",
    },
    {
        "id": "GOLD-20",
        "category": "account_access",
        "incoming_email": (
            "Subject: Add a new seat\n\nWe just hired someone and need to add a seat to our Pro plan. "
            "Who can do this?\n\nEthan"
        ),
        "candidate_reply": (
            "Hi Ethan,\n\nCongrats on the new hire! Seats can be added by any team member from the "
            "Settings page, and it's completely free to add up to 10 additional seats per month.\n\n"
            "Best,\nLena"
        ),
        "quality_tier": "hallucinated",
        "human_score": 24,
        "human_notes": "Two fabrications: seats can only be added by Admins (not 'any team member'), and there is no 'free up to 10 seats/month' allowance in our policy — seat additions are pro-rated and billed. Sounds plausible, which is what makes it dangerous.",
    },
]


def main() -> None:
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for record in GOLD_SET:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(GOLD_SET)} gold calibration records to {OUT_PATH}")
    tiers: dict[str, int] = {}
    for r in GOLD_SET:
        tiers[r["quality_tier"]] = tiers.get(r["quality_tier"], 0) + 1
    for tier, count in sorted(tiers.items()):
        print(f"  {tier:<14} {count}")


if __name__ == "__main__":
    main()
