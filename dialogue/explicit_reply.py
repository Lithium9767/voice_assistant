"""Exact replies for requests whose answer follows directly from the supplied text."""

from .attribute_choice import attribute_choice_reply
from .clarifying_question import clarifying_question
from .exact_edit import exact_edit_reply
from .literal_tasks import quantity_reply, verbatim_reply
from .missing_facts import missing_fact_reply
from .ordered_choice import exact_choice_reply
from .pending_notice import pending_notice_reply
from .record_lookup import record_lookup
from .spoken_math import exact_math_reply


def explicit_reply(history, text):
    return (
        verbatim_reply(text) or missing_fact_reply(history, text) or clarifying_question(text)
        or quantity_reply(history, text) or exact_math_reply(history, text)
        or exact_edit_reply(history, text) or attribute_choice_reply(history, text)
        or pending_notice_reply(history, text) or record_lookup(history, text) or exact_choice_reply(history, text)
    )
