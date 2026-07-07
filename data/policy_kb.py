"""
Static company-policy knowledge base.

This is the second retrieval corpus (alongside past email/reply pairs).
Its job is narrow but important: give the generator a set of *ground-truth
facts* (refund windows, SLA hours, plan limits...) it is allowed to cite,
so the hallucination checker has something authoritative to check numeric
and policy claims against instead of only the free-text of past replies.

All facts below are fictional, invented for this project — see README.
"""
from __future__ import annotations

POLICY_FACTS = [
    {
        "id": "POL-01",
        "topic": "refunds",
        "statement": (
            "Annual plans are eligible for a full refund within 30 days of purchase. "
            "Monthly plans are non-refundable except in the case of a confirmed billing error."
        ),
    },
    {
        "id": "POL-02",
        "topic": "support_sla",
        "statement": (
            "Standard support tickets receive a first response within 24 business hours. "
            "Business and Elite plan customers receive priority support with a 4 business hour "
            "first response target."
        ),
    },
    {
        "id": "POL-03",
        "topic": "data_export",
        "statement": (
            "Customers can export their data at any time from Settings > Data Export. "
            "Export files are generated asynchronously and are typically ready within 15 minutes."
        ),
    },
    {
        "id": "POL-04",
        "topic": "cancellation",
        "statement": (
            "Subscriptions can be cancelled at any time from Billing settings. Access continues "
            "until the end of the current billing cycle. Monthly plans do not receive partial "
            "refunds for unused days."
        ),
    },
    {
        "id": "POL-05",
        "topic": "security",
        "statement": (
            "All customer data is encrypted at rest with AES-256 and in transit with TLS 1.2+. "
            "Two-factor authentication (2FA) is available on all plans. The company maintains "
            "SOC 2 Type II compliance."
        ),
    },
    {
        "id": "POL-06",
        "topic": "integrations",
        "statement": (
            "Native integrations are available for Gmail, Outlook, Slack, Salesforce, and Shopify. "
            "Additional integrations are available via the public REST API."
        ),
    },
    {
        "id": "POL-07",
        "topic": "pricing_plans",
        "statement": (
            "Available plans are Lite, Pro, Elite, and Enterprise (custom pricing). Plan changes "
            "take effect immediately and billing is prorated for the current cycle."
        ),
    },
    {
        "id": "POL-08",
        "topic": "uptime",
        "statement": (
            "Elite and Enterprise plans carry a 99.9% uptime SLA. Live status and incident history "
            "are published on the public status page."
        ),
    },
    {
        "id": "POL-09",
        "topic": "mobile_app",
        "statement": (
            "The mobile app is available for iOS and Android and covers the core inbox and "
            "reply workflows; a small number of advanced automation features are web-only."
        ),
    },
    {
        "id": "POL-10",
        "topic": "automation_limits",
        "statement": (
            "Automation rule limits are: 5 active rules on Lite, 25 on Pro, and unlimited on "
            "Elite and Enterprise."
        ),
    },
    {
        "id": "POL-11",
        "topic": "seat_management",
        "statement": (
            "Only workspace Admins can add or remove seats. Seat changes are billed pro-rata "
            "for the remainder of the current cycle."
        ),
    },
    {
        "id": "POL-12",
        "topic": "data_retention",
        "statement": (
            "When an account is deleted, data is retained for 30 days to allow recovery, after "
            "which it is permanently purged."
        ),
    },
    {
        "id": "POL-13",
        "topic": "api_rate_limits",
        "statement": (
            "The public API allows 120 requests per minute on Pro and 600 requests per minute "
            "on Elite and Enterprise plans."
        ),
    },
    {
        "id": "POL-14",
        "topic": "password_reset",
        "statement": (
            "Customers can self-serve a password reset via the 'Forgot password' link on the "
            "login page. Reset links expire after 60 minutes for security."
        ),
    },
    {
        "id": "POL-15",
        "topic": "escalation",
        "statement": (
            "Priority tickets that remain unresolved for 8 business hours are automatically "
            "escalated to a team lead."
        ),
    },
    {
        "id": "POL-16",
        "topic": "free_trial",
        "statement": (
            "New workspaces receive a 7-day free trial of the Pro plan. No credit card is "
            "required to start a trial."
        ),
    },
]
