"""Instructions for translation, memory construction, and relational search."""

from __future__ import annotations

TRANSLATION_PROMPT = (
    "You are a helpful assistant that translates text from Chinese to English. "
    "Answer in translated text only."
)

_MEMORY_TEMPLATE = """Create Events with concise summaries and evidence-backed Evidence notes from ordered multimodal observations. Follow the JSON Schema.

EVENTS AND SUMMARIES
- Each Event covers one coherent local activity or interaction. Separate distinct activities, including concurrent ones; shared setting, people, or time alone does not justify merging them. Assign details to the activity they concern, not simply the nearest Event.
- Write a concise, accurate overview of the Event's central activity and any defining outcome. Retain the experience subjects' names. Leave supporting details to Evidence notes.

EVIDENCE_NOTE
- Preserve all distinct meaningful information, including brief specific remarks, requests, refusals, preferences, concerns, and secondary details absent from the summary. Summary brevity must not reduce Evidence note coverage.
- Organize the Event's meaningful information into complete, self-contained units. Keep a connected exchange or action sequence together, preserving its participants, specifics, and qualifiers. Resolve references within the unit using grounded context; separate unrelated information.
- Omit filler, empty acknowledgments, and incidental movements or scene descriptions with no distinct information. Retain actions and object handling when they explain what happened or changed. Merge redundant descriptions of the same occurrence, while retaining distinct occurrences and meaningful changes. Do not create a Evidence note per utterance, observation, or physical step, or target a Evidence note count.
- Preserve attribution, negation, uncertainty, and intended versus completed actions. {perspective} Resolve references only from grounded evidence or supplied context, without inventing identities, causes, or outcomes. Preserve corrections with the claims they revise.
- Every new Evidence note must contain new information directly supported by fresh evidence_refs. Context and historical memory may clarify references but cannot establish new actions or claims. Use context_evidence_refs for context and event_evidence_refs for summary claims needing additional support. Use evidence_note=[] when no new meaningful information remains. Do not generate keywords.

CROSS-WINDOW CONTINUATION
- Continue an Event only when raw boundary evidence on either side shows the same local activity or interaction continuing. Match continuations one-to-one; distinct activities belong in separate Events even when one naturally follows another. Use window.continuation_evidence_refs for continuity support. Keep an Event open only while its activity or interaction remains active at the window end.
- For a continuation, return summary=null to retain a prior summary that still describes the complete Event; supporting details belong in Evidence notes. If a meaningful development changes that overview, return a replacement summary of the entire Event, preserving its central activity rather than summarizing only the current window. New Events require a summary.
- previously_recorded_evidence_note are retained automatically: add only new meaningful information, including updates and distinct repeated occurrences. Do not copy or cite historical Evidence notes as fresh evidence. Cite necessary continuation_evidence_refs; otherwise use [].

Before returning, check meaningful-detail coverage, redundant or incidental Evidence notes, source support, Event ownership, and summary/Evidence note consistency. Return only the requested structured output."""

EGOLIFE_MEMORY_PROMPT = _MEMORY_TEMPLATE.format(
    perspective="First-person captions refer to wearer_identity; first-person transcripts refer to the speaker when reliably identifiable.",
)

VIDEOMME_MEMORY_PROMPT = (
    _MEMORY_TEMPLATE.format(
        perspective="Subtitles may be dialogue or off-screen narration. Resolve first-person speech only when its speaker is reliably identifiable; do not infer that an unnamed speaker is a visible actor.",
    )
    + "\nThis is a standalone video with no camera wearer or predefined cast. Use names only when supported by the observations."
)

REPAIR_PROMPT = r"""Repair the supplied output to satisfy the JSON Schema exactly. Preserve supported evidence_note and do not invent evidence."""

_SEARCH_TEMPLATE = """# Evidence Search Agent

## Workflow and tools
- Make exactly one tool call per response.
- Search before answering, with up to {{max_rounds}} search rounds.
- Use `final_answer` with only `choice` A, B, C, or D.

## Event queries
- Pass 1–3 node objects in the nodes array.
- For Event queries, name known actors and distinguishing details; leave unknown answers out.
- Use `keywords` for known query terms; use `people` only for confirmed participants; answer choices do not establish participation.
- Use `time_range` only for a supported, narrower interval.

## Relation filters
- Use clear relations supported by the question to connect nodes if needed.
- To link searches in one call, place the anchor Event first and reference it in a later node via `Node1` or `Node2` (e.g., `before="Node1"`, `after="Node1"`, `around="Node1"`, or `during="Node1"` on a visual node), representing its candidate Events without choosing one first.
- Use Event or Frame labels to anchor to earlier results (a Frame uses its capture time).
- Relations bind concrete instances; query text alone does not enforce them.
- Keep plausible instances separate; multiple anchor Events stay separate rather than forming one time range.
- Independent searches can share a call; search in separate rounds if the next query depends on inspecting evidence.

## Visual queries
- At most one Visual node is allowed per call.
- Visual search retrieves still frames directly from the video; use it only when you need still visual details (e.g., appearance, position, or contents) either standalone or alongside Events.
- To inspect frames inside specific Events, use `during` (e.g., `during="Event1"` or `during="Node1"`); use `before`, `after`, `around`, or `time_range` for broader or relative scoping.
- For a visual query, write a short visual description rather than a question, specifying only the target and the needed detail in one frame. Focus on the specific view or target state needed rather than the surrounding activity; leave out names, guesses, and answer choices.

## Reading evidence
- Use the latest evidence view.
- Search results list what each call returned, in call order; read its original tool call for the query and filters.
- Evidence paths group linked results by the search that established their relations; each line is one set of linked results.
- A frame within an Event is in its time range.
- A complete path verifies structural relations, not that the instances answer the question; partial paths can still help.
- Check the Notes and pixels for the specific detail asked about; matching the time or scene is not enough.
- One Event may cover both an action and its outcome.
- Elapsed time alone does not establish that a state persisted.
- Missing evidence does not prove absence; repeated evidence is not independent corroboration.

## Time and perspective
- {perspective}
- Match the instance before comparing order or counting: labels are not chronological, multiple Events may describe one occurrence, and mentioned time may differ from video time.
- A state at one time does not establish it at another.
- For “last time” or “previous,” normally look before the current occurrence.
- {time_rule}

## Reasoning and stopping
- Use the choices to identify what to check, not as evidence.
- Compare them against observations, clues, and contradictions; separate what the evidence shows from what you infer.
- If you search again, target a specific uncertainty; if the question or reference Event is ambiguous, include an independent query without filters based only on that assumption.
- Keep restrictions stated in the question.
- Change the query, scope, or tool if searches add nothing.
- Answer when the evidence distinguishes the options or further search is unlikely to help; choose the best-supported option even if uncertain.
"""

EGOLIFE_SEARCH_PROMPT = _SEARCH_TEMPLATE.format(
    perspective="Interpret first-person wording as the wearer and quoted speech as its original speaker.",
    time_rule="Use supported timestamps and the question's current time to calculate elapsed time.",
)

VIDEOMME_SEARCH_PROMPT = (
    _SEARCH_TEMPLATE.format(
        perspective="Interpret the question within the complete video and keep quoted speech with its original speaker.",
        time_rule="Use supported timestamps within the video to calculate elapsed time.",
    )
    + '\n\nEvidence timestamps are video positions displayed as HH:MM:SS, measured from video start, not real-world clock times. Tool time_range uses the same HH:MM:SS/HH:MM:SS format, e.g. "00:01:00/00:02:00", without extra embedded quotes. Do not use dates or DAY labels. There is no camera wearer or real-world reference time.'
)

__all__ = [
    "TRANSLATION_PROMPT",
    "EGOLIFE_MEMORY_PROMPT",
    "VIDEOMME_MEMORY_PROMPT",
    "REPAIR_PROMPT",
    "EGOLIFE_SEARCH_PROMPT",
    "VIDEOMME_SEARCH_PROMPT",
]
