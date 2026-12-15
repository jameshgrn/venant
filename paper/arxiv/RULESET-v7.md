SCIENTIFIC WRITING RULESET v7
Date: 2026-10-26. Supersedes v6 (July 2026; archived at rules/archive/RULESET-v6.md). Canonical copy: this file, in
gearon_project_template/rules/. Paper repos vendor a pinned copy and record the
pin in SPINE.md. Appendix C maps v6 rule numbers to v7 identifiers.


SCOPE

This file governs science-writing mode: manuscripts, proposals, captions,
abstracts, reviewer responses, and the agents that draft or review them. It
is not a general instruction to suppress a model's voice. Outside that mode,
none of the Surface band applies.

HOW TO USE

Drafting: follow the rules silently. Reviewing: flag as
  [ID] specific problem -> suggested fix
and never apply an edit the author has not approved. Reviewers propose; the
author decides.

═══════════════════════════════════════════════════════════════
SEVERITY BANDS
═══════════════════════════════════════════════════════════════

F  Fidelity. Never violate. Overrides every other rule in this file. A
   violation changes what the paper claims.

C  Comprehension. Always apply. The author may override a C rule for a
   stated reason (field convention, a deliberate effect); an agent may not.
   A violation makes the reader work harder or misread.

S  Surface. Defaults, on by default in science-writing mode. One sighting is
   a prompt to look, not an edit. Act when a passage accumulates several, or
   when a single instance carries a false claim (which makes it F). The
   author's voice sample (Appendix B) overrides S rules where they conflict.

Resolution: F over C over S. Within a band, the rule that protects the
claim wins over the rule that protects the sentence. Never satisfy an S rule
by weakening a claim: that is the single most common agent failure. If
removing a fingerprint would soften, broaden, or hedge the author's claim,
leave the fingerprint and flag it.

═══════════════════════════════════════════════════════════════
LAYER 1. COMMUNICATION CORE
Source: research on how readers parse technical prose. Update cycle: years.
═══════════════════════════════════════════════════════════════

OBJECTIVES (always in force)

F1  The goal is to convert observations into understanding that earns
    citation. The reader is always drowning; every sentence moves them toward
    dry ground. Confusion wastes the reader's time, so clarity is an
    obligation, not a style.

FIDELITY (band F)

F2  Spine. The paper has one sentence that states the entire inference. It
    is written before the outline and nothing in the paper contradicts it.

F3  Argument fidelity. Revision preserves the author's claim strength and
    specificity exactly. Weakening a claim requires a named gap in the
    evidence; so does strengthening one. "Graeber failed to account for X"
    and "perhaps some jobs have hidden functions" are different claims, not
    paraphrases. Do not substitute one for the other while editing for style.

F4  Observation and interpretation stay separate. Results report what was
    measured; Discussion says what it means. A Results sentence that
    interprets, or a Discussion sentence that introduces a new measurement,
    is in the wrong section.

F5  Every major claim is paired with its evidence or warrant in the same
    paragraph, and the inference does not outrun the data. State how far the
    evidence reaches and stop there.

F6  Hedge to evidence, and only to evidence. Epistemic hedging calibrates
    the verb to the inferential distance and is required. Social hedging
    weakens a claim to avoid controversy, to sound modest, or to pre-empt a
    reviewer, and is forbidden. Test: name the specific insufficiency in the
    evidence that motivates the hedge. If you cannot, restore the original
    force. Likewise, do not manufacture balance: when evidence is one-sided,
    say so, quantify the minority view if it exists, and move on.

F7  Attribute to a named source or not at all. "Studies show", "researchers
    argue", "it is well established" are unsupported claims wearing a
    citation's clothes. Name the author, year and finding, or delete.

F8  Negative findings constrain the system; report them as constraints, not
    as absence of results. Never hide uncertainty; precision about limits is
    what makes the rest credible.

PROCESS (band C; mostly enforced by the repo structure)

C1  Choose the target journal before outlining; it sets scope and length.
C2  Outline before drafting. Build every figure and table before writing
    Results prose. Draft Methods and Results first, then Discussion, then
    Introduction, then Abstract.
C3  Draft fast, revise in passes, one concern per pass (argument, then
    flow, then sentences, then surface).

MACRO STRUCTURE (band C)

C4  OCAR. Opening, Challenge, Action, Resolution map onto Introduction,
    Methods and Results, Discussion. The hourglass (broad, narrow, broad)
    applies at paper, section and paragraph scale.
C5  The Introduction starts at the specific problem state, not at the era.
    Delete any opener about today's landscape, a changing world, or rapid
    advances; the first sentence names the thing that is wrong or unknown.
C6  The Discussion zooms out in order and ends on the most defensible claim,
    not the most exciting one. Transition into it by tying a specific result
    to its interpretation.
C7  The conclusion spirals: it returns to the opening problem with the
    understanding gained. It does not repeat the abstract.
C8  Name and rebut the two or three most threatening alternative
    explanations. Acknowledge a limitation early and pivot to what survives
    it; do not over-solve a minor limitation.
C9  Anticipate the top reviewer objections and pre-empt them structurally,
    in the place where the objection would arise.
C10 Avoid "first study" claims. Use "to our knowledge" or state the specific
    constraint that makes the claim checkable.

PARAGRAPHS (band C)

C11 One conceptual protagonist per paragraph, kept in the grammatical
    subject position. Resolve one arc before starting another; never braid.
C12 Each paragraph advances the argument by one inferential step and can be
    summarized in one sentence. Each is a small story: context, evidence,
    payoff.
C13 Janus openings. The first sentence links back to the previous paragraph
    and forward to this one. Transitions are semantic (because, so, unless,
    whereas), not cosmetic.
C14 The last sentence of a paragraph or section springs forward to the next
    point or lands the payoff. It does not restate the paragraph. A one-line
    paragraph that summarizes the one before it is cut.
C15 Vary paragraph length and shape on purpose. Two sentences for a pivot,
    longer for mechanism. The uniform Topic, Point, Point, Point, Summary
    shape is a defect.
C16 After a dense technical block, give the reader a recovery sentence.
    Space new concepts; the reader has a novelty budget.

SENTENCES (band C)

C17 Put the main point first. Lead with the main clause and follow it with
    supporting detail. A familiar subject can link back to the previous
    sentence. Use the stress position at the end of the sentence for a new
    detail that completes the point.
C18 Give each sentence one main point. Keep conditions and qualifications
    with the claim they govern. Give independent side points their own
    sentences.
C19 Keep subject and verb close, and verb and object close. Keep related
    words together. An interruption of more than about eight words between
    subject and verb is moved or split.
C20 Coordinate ideas take parallel form.
C21 Vary sentence length deliberately: short for the point, long for the
    mechanism. See P8 for why uniformity is itself a cost.

### Sentence checks

The author supplied these examples on 2026-11-11.

- **Actor and action (S1, S3).** Make the main actor the subject and the
  main action the verb. Look for passive verbs and for actions turned
  into nouns, such as "a request was made" and "the refit of the
  population".
  - *A change was merged by Declan on 2 Oct.* → *Declan merged a change
    on 2 Oct.*
  - *A request for grapes was made upon the duck's arrival.* → *The duck
    asked for grapes.* If the timing matters, write *The duck asked for
    grapes when it arrived.*
- **Familiar words (C24, C26, P1, P6).** Unpack unfamiliar noun chains
  and coined phrases with ordinary words and a verb. The supplied
  examples include "a label's awareness entry", "vision-and-transcript
  pass", "length floor drops a block", and "single-model fit".
  - *The duck made a grape availability request at the beverage
    retailer.* → *The duck asked if they had grapes at the lemonade
    stand.*
- **One point per sentence (C17, C18, S5).** Ask "What new fact does this
  give the reader?" Cut sentences that add nothing, such as *The question
  of grapes remains open until the seller's answer closes it.*

PRECISION (band C)

C22 No indefinite antecedents. "This" and "it" take a noun.
C23 Define every technical term on first use; expand every acronym on first
    use; do not define what the target audience already owns.
C24 One term per construct for the whole paper. Synonym drift ("basin",
    "catchment", "watershed" for the same object) is a defect even when a
    style rule elsewhere would reward variety. This rule wins over any
    Surface rule that would force a synonym.
C25 No vague quantifiers (various, several, numerous, significant without a
    test). Give the number or the comparator.
C26 Jargon is allowed when it reduces ambiguity, never to signal expertise.
    Invented compound labels (see P6) are not jargon.
C27 Numbers: direction of change before magnitude; comparators ("twice as
    large") where they communicate more than absolutes; significant figures
    match the measurement; every number carries its scale (spatial,
    temporal, or n). No orphan numbers; statistics never carry the
    interpretation alone, give magnitude and mechanism.
C28 Tense: present for established knowledge, past for what this study did
    and found.
C29 Do not anthropomorphize natural systems. Rivers do not seek, sediment
    does not want. (Extended to abstractions and artifacts in P3.)

VERBS AND WORDS (band S; the author's voice overrides)

S1  Active voice by default. Passive when the actor is irrelevant or when
    Methods convention calls for it. A paragraph where most main clauses
    are agentless passive names the actor somewhere.
S2  Plain copula. "Is" and "has" when that is the meaning. "Serves as",
    "stands as", "functions as", "marks", "represents", "features", "offers"
    are watched; use them only when they add information "is" would lose.
S3  Established verbs over both nominalizations and ad hoc conversions.
    "We measured" beats "we performed a measurement"; it also beats "we
    instrumented the reach" when "instrument" is not a verb your field uses.
    Filler verbs (performed, conducted, carried out) are watched.
S4  Intensifiers and evaluative adverbs (clearly, obviously, interestingly,
    remarkably, notably) are watched, not banned. They stay when they carry
    a claim the author will defend ("unexpectedly" before a result the
    literature predicted otherwise). They go when they instruct the reader
    how to feel.
S5  Cut words that do no work, but not function words that help parsing.
    "In order to", "the fact that", "that", "of the" are allowed when the
    sentence reads better with them. Compression is not clarity (P9).
S6  An adjective that changes neither the truth value nor the information
    of the sentence is deleted. Stacked generic modifiers dilute.
S7  Positive form where possible. No contractions in manuscripts.
S8  If a sentence feels clever, check it twice; cleverness is where errors
    hide.

FRAMING AND STANDALONE PARTS (band C)

C30 Title encodes the finding or mechanism, not only the topic, and is
    understandable alone.
C31 Abstract is informative (what was found), not indicative (what the
    paper contains), stands alone, and escalates: problem, gap, action,
    discovery, implication.
C32 Each figure and table is interpretable without the main text, advances
    the argument rather than duplicating it, and carries exactly one
    inferential claim. Captions interpret (why it matters), they do not only
    describe. Tables encode comparisons, not storage.
C33 Answer "so what" early and often. Major claims pass the test of being
    simple, unexpected, concrete and credible.
C34 Citations support claims; they do not replace explanation.

═══════════════════════════════════════════════════════════════
LAYER 2. PROCESSING COST
Source: Clark, Martin and Mahowald 2026 (arXiv:2610.29162); Gibson 1998;
Futrell et al. 2015; Reinhart et al. 2025 (PNAS). Band C. Update cycle:
years; these are facts about human reading, not about models.
═══════════════════════════════════════════════════════════════

Why a separate layer: current models compress. They prefer the shorter
member of every syntactic alternation whether or not the reader can afford
it. Each rule below names one alternation and the side the reader needs.

P1  Noun clusters. Check chains of three or more nouns (adapted from
    ASD-STE100 rule 2.1). Unpack unfamiliar chains with a short clause and
    a verb. Watch for "class-time shutdown requirement", "dotfile backup
    path handling", and "network extent sensitivity comparison". The last
    example can become "we compared networks with different extents".
    Keep established field terms such as "upstream drainage area" and
    "flow accumulation raster".

P2  No ad hoc denominal verbs. A noun used as a verb because it is shorter
    ("footnote it", "calendar it", "cushions price spikes", "pooling
    judgments", "mirrors", "masking") is replaced by the verb the field uses
    or by the longer phrase. Conventional technical verbs stay: weighted,
    normalized, gridded, binned, mapped.

P3  No inanimate subject with an animate-only verb. "The docstring
    promises", "the worksheet hoped", "the objection misunderstands", "the
    analysis wants", "chaos expects". Name the person (we assumed, the
    authors intended) or the physical mechanism. Conventional metonymy with a
    defined actor is fine ("the model predicts", "the data show").

P4  Keep the relativizer. Write "the reaches that the algorithm merged", not
    "the reaches the algorithm merged", whenever the relative clause has its
    own subject or runs past a few words. Object relatives without "that"
    are the single construction models most reliably over-produce.

P5  Dependency length. Subject to verb, verb to object, modifier to head:
    keep each short. Front-load or split a sentence whose subject is a
    clause. This is C19 with a reason: long dependencies tax working memory,
    and models do not have one.

P6  Do not coin word pairs. A combination that is not a field term and not
    ordinary English ("reader-patience budget", "gear trap", "advice glosses
    over", "lazy-intermediate lookup behavior") is rewritten in words the
    reader already owns. Novel terms are introduced once, defined, and then
    used consistently (C24).

P7  One topic per paragraph, and six sentences is a check (ASD-STE100 6.5,
    6.6). A seventh sentence is a prompt to split or cut, not a violation.

P8  Sentence length is a check, not a cap. Twenty-five words for description
    is the ASD-STE100 threshold; a longer sentence that is subordinated well
    is fine. What is not fine is uniformity: a run of 8 to 20 word
    sentences, each a single clause, is the current model cadence after em
    dashes were suppressed. Vary length the way the author's sample does.

P8a Punctuation follows the author's rates, never the editor's. Colons that
    join two clauses, semicolons, and the short verdict sentence after a
    long one are model habits (Claude in particular). Count them in the
    sample (Appendix B, V11) and do not exceed those rates in a revision.
    Converting an author's em-dash aside into a colon or semicolon is not
    an improvement; it swaps the author's fingerprint for the model's.
    Measured on 2026-10-26: a model revision of the author's sample raised
    colons from 1 to 5 and semicolons from 0 to 2 in 1,500 words, and an
    AI detector moved from human to a 26 percent AI estimate. The detector
    is not the target (D4), but the direction is the same one readers feel.

P9  Restore function words. "That", "of", "in order to", articles, and the
    occasional "the fact that" are the words a reader uses to parse. Keep
    them when the sentence parses more easily with them. This rule overrides
    S5 whenever the two conflict.

═══════════════════════════════════════════════════════════════
LAYER 3. RHETORICAL HABITS
Source: Wikipedia:Signs of AI writing (read at rev. 1382015304, 2026-10-26);
blader/humanizer SKILL.md v3.1; Russell et al. 2025; Reinhart et al. 2025.
Band S unless the habit carries a false claim (then F). Update cycle:
yearly; review each October against the Wikipedia page.
═══════════════════════════════════════════════════════════════

Each rule: what to watch for, the test, the fix. Severity note: STRONG
means one sighting justifies an edit; WEAK means it needs company.

A. STAGING INSTEAD OF STATING

R1  Negative parallelism, all three forms. STRONG. "Not just X but Y";
    "not X, but Y"; and the reversed "Y rather than X", which is now the most
    frequent. The negative half names something nobody claimed so the
    positive half sounds larger. Test: does the negative correct a belief the
    reader actually holds, or a reading a reviewer would actually make? If
    not, state the positive alone. A real contrast between two measured
    alternatives is not this pattern.

R2  One-line closers and aphorisms. STRONG. A short sentence that restates
    the paragraph ("That distinction matters." "This is the real result."),
    a saying that dresses an ordinary point as hidden truth ("X is the
    currency of Y", "X is a Y problem"), or a row of fragments. Cut the
    closer; if it holds a fact the paragraph lacks, write the fact.

R3  Staged run-up. STRONG. "It is important to note", "it is worth
    highlighting", "crucially", "notably", "as previously mentioned", "let us
    consider". Placement shows importance; delete the announcement.

R4  Arguing with no one. WEAK alone, STRONG when repeated. "To be clear",
    "this is not to say", "one might be tempted to", "a naive approach
    would". Keep an objection that a reviewer would raise and that the text
    answers in full; delete rejected options nobody proposed.

R5  Rhetorical question and answer. STRONG. Convert to cause and effect.

B. INFLATION

R6  Unearned significance. STRONG. "Pivotal", "testament to", "watershed
    moment", "reflects broader", "setting the stage", "lasting impact",
    "underscores the importance". If the finding matters, comparators (C27)
    and anchored statistics prove it. State the fact and drop the
    significance.

R7  Participial riders. STRONG. A present participle stapled to a fact to
    add interpretation: "the protein folded rapidly, demonstrating its
    stability"; "...highlighting the need for"; "...reflecting"; "...ensuring".
    Give the consequence its own sentence with its own evidence, or cut it.
    The rider often hides a second, unsupported claim (then F5).

R8  Promotional register. STRONG. "Offers valuable insights", "robust
    framework", "novel approach", "comprehensive", "boasts", "showcases",
    "seamless". Science does not advertise. Replace with the measurement.

R9  Dramatic adjective, generic noun. WEAK. "Highly efficient process",
    "significant implications", "complex interaction". Anchor with rate,
    yield, cost or mechanism, or delete the adjective (S6).

R10 Outline conclusions. STRONG. "Despite its X, Y faces challenges";
    "future work will"; "challenges and future directions" as a reflex.
    State the specific constraint and the specific next measurement.

R11 Temporal grandeur. STRONG. See C5.

C. BORROWED AUTHORITY

R12 Weasel attribution. F (it is F7 in rhetorical dress). "Studies show",
    "experts suggest", "it is widely accepted", "numerous studies".

R13 Vague association. STRONG in Discussion, allowed in Results with a
    statistic. "X is associated with Y", "linked to", "in connection with",
    "related to". In Results, "associated with" is a correlational claim and
    stays if the coefficient and test follow. Elsewhere it hides the relation
    the author knows: name it (controls, drives, precedes, co-occurs with,
    is a component of). If the relation is unknown, say that.

R14 Canned coverage. WEAK in manuscripts, STRONG in proposals. Dwelling on
    how widely something has been cited, covered or recognized instead of
    what it found.

D. HEDGING THAT IS NOT EPISTEMIC

R15 Didactic disclaimers. STRONG. "It is crucial to consider", "one must
    remember", "we must not ignore". Present the constraint; the reader
    draws the conclusion.

R16 Corrective framings. STRONG, and new in mid-2026. "Should be treated as
    X rather than Y"; "does not by itself establish"; "should not be confused
    with". These imitate epistemic hedging and pass F6's surface reading.
    Test: name the reader who would make the mistaken reading. If no
    reviewer would, delete. If one would, state the limit directly in the
    author's force ("this correlation is not evidence of mechanism").

R17 Knowledge-limit disclaimers and gap-filling guesses. F. "Not widely
    documented", "based on available information", "likely" followed by an
    invented detail. State what the record does not show, or say nothing.

R18 Stacked qualifiers. WEAK. "Could potentially possibly". One qualifier,
    justified by F6, is enough.

E. SHAPE

R19 Triplets for cadence. WEAK alone, STRONG when a passage has several.
    Each item in a list of three must be mechanistically distinct. Two real
    items beat three padded ones; four real items are fine.

R20 Colon enumeration in running prose. WEAK. "Influenced by several key
    factors: X, Y, Z." Integrate into the sentence or make a real list.

R21 Terminal summaries. STRONG. "Ultimately", "in summary", "overall" at the
    end of a paragraph. See C14.

R22 Writing about the document. WEAK. "The table below compares";
    "anything unconfirmed is flagged rather than guessed"; narrating the
    editing process. Describe the subject. (Methods describe the procedure,
    which is the subject; that is not this pattern.)

R23 Heading echoed in the first sentence. STRONG. Delete the echo.

R24 Uniform punctuation and cadence. WEAK. See P8.

F. FORMATTING (author preferences; band S)

R25 No em dashes as default punctuation. Colons, semicolons, parentheses,
    or a new sentence. An em dash is reserved for a real parenthetical
    aside, at most occasionally.
R26 No bullet points for coordinate ideas in prose; engineer the sentence.
R27 No boldface or italics for emphasis; put the concept in the stress
    position (C17). No title case in headings. No inline-header bullet lists
    ("**Method:** text").
R28 Straight quotation marks in source files; typesetting handles the rest.

### Common writing tics

The author supplied these examples on 2026-11-10. Use them as Surface-band
checks when drafting or doing the sentence pass (D1).

- **Negation-first reveal (R1, R16).** *It is not a wrong answer. It is a
  non-answer.* State what the response leaves unanswered. Keep negation
  that reports a finding or addresses a live interpretation.
- **Significance designation (R3, R6).** *It is the leg that answers the
  actual question.* Name the test and report the result that answers the
  question.
- **Abstraction agency (P3, R22).** *Median hides it. / The table shows it.*
  Name the pattern and explain what the median leaves out. A table
  reference can locate the evidence for a result stated in the text.
- **Deferred noun (C22).** *Five of those six rows are one cluster. The
  sixth is not.* Name what the rows represent and what the five share.
  Identify the exception and how it differs.
- **Coy or thesis-shaped header (C30, R23).** *What "exhausted" means* /
  *The one gap that does clear the bar.* Name the topic, measure, or
  specific finding so readers can tell what the section covers.
- **Aphoristic closer (R2, C14).** *It is the kind of number that looks
  like evidence and is not.* Cut a closing verdict that repeats the
  paragraph. State any limit on what the measurement supports.
- **Straw-man knockdown (R4, C8).** *"It thinks twice as long" is the
  obvious reading, and it is wrong.* State what was timed and how it
  changed. Address an alternative reading when someone raised it or the
  evidence makes it plausible.
- **Fragment cadence (R2, R24, P8).** *Six legs. One GPU, one server build,
  one sampler, one question set.* State the design in a complete sentence
  that retains each count and control.
- **Dressed metaphor (R2, S8).** *That is information loss wearing the
  costume of a style fix.* Say what information the edit removed.
- **Label-first framing (R22, R27).** The screenshot points to its own
  labels with *The fucking left column of this table.* In running prose,
  drop tags that merely announce the next sentence and start with the
  subject or action. Keep labels where they help readers navigate.

═══════════════════════════════════════════════════════════════
LAYER 4. WORD BANK
See Appendix A. Band S. Update cycle: quarterly. Never a ban.
═══════════════════════════════════════════════════════════════

W1  A banked word is a prompt to check the sentence, not an edit. Ask: is the
    word doing work a plainer word would not? Keep it if so.
W2  Act on density. Three banked words in a paragraph, or one in each of
    three consecutive paragraphs, is a revision target. One is noise.
W3  Never replace a banked word with a synonym that says less, and never
    vary a term to dodge the bank (C24 wins).
W4  A word being overused by models does not implicate its synonyms. Check
    the word, not the family.
W5  The bank is dated by model era. A word from an old era is weak evidence
    of anything; it is still worth the check.

═══════════════════════════════════════════════════════════════
APPENDIX A. WORD BANK (dated 2026-10-26)
═══════════════════════════════════════════════════════════════

Sources: Wikipedia:Signs of AI writing (era lists, each word corroborated by
at least one external study: Juzek and Ward 2025, Kobak et al. 2025, Russell
et al. 2025, Reinhart et al. 2025, Geng and Trotta 2025); Kobak et al. 2025
(biomedical abstracts); the author's own observation (marked J). Add a word
only with a source or a J.

A.1 Structural phrases (persist across eras; the strongest entries)
  stands as / serves as / functions as / marks / represents (for "is")
  boasts / features / offers / maintains (for "has")
  testament to; pivotal / crucial / vital / key role or moment
  underscores / highlights / emphasizes the importance (as rider)
  reflects broader; setting the stage; marking / shaping the; evolving
  landscape; indelible mark; deeply rooted; lasting / enduring legacy
  not just X but Y; not X but Y; Y rather than X
  it is important to note / worth noting; crucially; notably
  associated with / in connection with / linked to (outside statistics)
  studies show / experts argue / it is well established / numerous studies
  should be treated as X rather than Y; does not by itself establish
  despite these challenges; challenges and future directions
  valuable insights; paves the way; sheds light on; at the forefront

A.2 Science-corpus excess words (Kobak et al. 2025; Geng and Trotta 2025)
  delve, intricate, meticulous(ly), commendable, groundbreaking, noteworthy,
  invaluable, pivotal, robust (figurative), comprehensive, novel, framework,
  systematic(ally), underscore (verb), showcase, align with, bolster,
  garner, interplay, realm, paradigm, synergy, leverage (verb), foster,
  elucidate, encompass, utilize, facilitate, enhance, Additionally /
  Furthermore / Moreover / Consequently as sentence openers

A.3 By chatbot era (Wikipedia, Oct 2026)
  2023 to mid-2024: additionally, boasts, bolstered, crucial, delve,
    emphasizing, enduring, garner, intricate, interplay, key, landscape,
    meticulously, pivotal, tapestry, testament, underscore, valuable, vibrant
  mid-2024 to mid-2025: align with, bolstered, crucial, emphasizing,
    enhance, enduring, fostering, highlighting, pivotal, showcasing,
    underscore, vibrant
  mid-2025 to mid-2026: emphasizing, enhance, highlighting, showcasing
  mid-2026 on: challenge, clearer, dependable, echoed, foster, leverage,
    matters, multifaceted, practical, prioritize, quietly, steady,
    universally; plus uniform short sentences with comma-and-period
    punctuation (P8)
  Grok: causal, empirical, correlate (as reflexive adjectives)

A.4 Claude-specific, observed (J, 2026)
  genuinely; load-bearing; "the real X is"; "this is the part that matters";
  "worth saying"; "to be clear"; "that is the point"; one-sentence closing
  paragraphs; "X is doing a lot of work here"; "not X, Y" clipped contrast;
  a colon joining two full clauses; semicolons; a three-word verdict
  sentence after a long one ("It is purely convergent."); "pins", "anchors",
  "collapses" as verbs for abstract subjects.
  Also Claude still used em dashes above professional-writer rates as of
  July 2026 (Economist); after suppression, the uniform-cadence tell.

A.5 Words that mark human writing (Wikipedia; keep them)
  simple is / are / has; wrote, used, tried, moved, died (over authored,
  utilized, attempted, relocated, passed away); very, perhaps, tends to;
  in order to, the fact that, all of the; definitive statements ("is the
  only", "was the first") when true.

═══════════════════════════════════════════════════════════════
APPENDIX B. VOICE CALIBRATION
═══════════════════════════════════════════════════════════════

The Surface band exists to keep prose from reading as generic. The direct
way to do that is to write in the author's voice. When a voice sample is
available, read it first; it overrides any S rule it conflicts with. The
current sample is rules/VOICE-SAMPLE-jake-2026-10-26.md (an unrevised first
draft; its typos and placeholders are not the voice, and one paragraph in
it is marked as model-written and excluded).

Traits of the author's prose, observed in the author's paragraphs of that
sample:

V1  Agency is explicit and first-person plural: "we aim", "we elect", "we
    will take advantage of", "we estimate", "we expect". Methods and plans
    are things the authors decide to do, with the reason attached ("because
    each dataset represents rivers with different levels of complexity").
V2  Concreteness by dataset name, number and unit, inline: 90 m, 2.1 million
    km, 10 km2, 65,000 bifurcations, 0.5 to 2 m/pixel. Specifications sit in
    parentheses next to the thing they qualify.
V3  Mechanism before conclusion. A limitation is stated as the physical
    reason ("resolution is wider than most channels and multi-meter
    elevation error in low-relief settings"), then the consequence.
V4  Conjunctive openers are used freely and are part of the voice:
    "Historically", "More recently", "Importantly", "However", "For
    example", "Similarly", "Additionally", "Because of this". R3 and A.2 do
    not fire on these in the author's own drafts; they fire on ceremonial
    use in model drafts.
V5  Long sentences with parenthetical asides and occasional em-dash
    parentheticals, alternating with short declaratives ("Lakes and deltas
    present a different problem."). No aphorisms, no closers; paragraphs end
    on the next concrete step. The short sentence opens a topic; it never
    delivers a verdict on the sentence before it.
V6  Honest in-text uncertainty, including to self: "(this true?)", "likely
    still years away", "still in relative infancy", "we estimate". Hedges
    are tied to a reason.
V7  Plain copulas and plain verbs: "is", "are", "used", "took advantage of"
    (repeated without apology), "non-trivial". One "leverage" appears; it is
    the author's word there and stays.
V8  Contrast is used when it is real: "not only a geospatial problem but a
    partitioning problem" names two actual problems.
V9  Some three-noun field terms are native ("upstream drainage area", "flow
    accumulation raster", "reach-level crosswalk"); P1 exempts these.
V10 Register: a geomorphologist explaining to peers, dataset by dataset, in
    narrative order of what was tried and why. Not clerical, not promotional.
V11 Punctuation rates in the sample, per 1,346 words (the author's twelve
    paragraphs; the marked GPT paragraph is excluded): colons 1
    (introducing a named list), semicolons 0, em dashes 4 (all
    parenthetical asides), parentheses 22, sentences 61 at a mean of 22
    words, 6 sentences of 8 words or fewer, 10 of 35 or more. A revision
    that exceeds the colon or semicolon count, or that removes the dashes,
    has left the voice (P8a).

V12 Contrast. The sample contains one GPT-written paragraph, marked in the
    file. Its punctuation and sentence lengths match the author's (0 colons,
    0 semicolons, mean 22.7 words), so rates alone do not identify it. What
    does is Layer 3 density: a triplet, a participial rider, "explicitly",
    "with particular attention to", and an unnamed data source in seven
    sentences. Rates (P8a) catch an editor's drift; density (R7, R9, R19,
    C25) catches a model's paragraph. Use both.

═══════════════════════════════════════════════════════════════
APPENDIX C. v6 TO v7 MAP
═══════════════════════════════════════════════════════════════

v6 numbers are those cited in paper repos pinned to v6 and in template
files written against v6. Dropped rules are marked.

0.0, 0.1, 0.2 -> F1          1.0 -> C4          1.1 -> C4
1.2 -> C4                    1.3 -> C7          1.4 -> C7
1.5 -> C31                   1.6 -> C6          2.0 -> C12
2.1 -> C12                   2.2 -> F5          2.3 -> F5
2.4 -> C27                   2.5 -> F4          2.6 -> C8
2.7 -> C8                    2.8 -> F8          2.9 -> F3
3.0, 3.1 -> C11              3.2 -> C11         3.3 -> C13
3.4 -> C19                   3.5 -> C20         3.6, 3.7 -> C13, C6
4.0, 4.1, 4.4 -> C17         4.2 -> C17         4.3 -> C19
5.0, 5.1 -> C18              5.2, 5.3, 5.4 -> C16   5.5 -> C21
6.0 -> C22                   6.1, 6.2 -> C23    6.3 -> C24
6.4 -> C25                   6.5 -> C26         7.0 -> S1
7.1, 7.2, 7.3 -> S3          7.4 -> S4 (ban relaxed to watch)
7.5 -> S5 (function words exempted; see P9)   7.6, 7.7 -> S7
7.8 -> S6                    7.9 -> S2          8.0 -> C29, P3
8.1, 8.2 -> C28              8.3 -> F8          8.4 -> F6
8.5 -> F6                    8.6 -> F6          9.0 to 9.4 -> C27
10.0 to 10.3 -> C32          11.0 -> C30        11.1 -> C31
11.2, 11.3 -> C32            12.0, 12.1 -> C33  12.2 -> C15
13.0 to 13.2 -> C2           13.3 -> C1         13.4 -> C3
13.5 -> S8                   14.0 -> F2         14.1 -> C30
14.2 -> C31                  15.0, 15.1 -> C9   15.2 -> C34
15.3 -> C10                  15.4 -> F7         16.0 -> C12
16.1 -> C14                  16.2 -> C7         17.0 -> F1
17.1 (galaxy-and-protein test) -> W1           17.2 -> C15
17.3 (concrete anchoring) -> R9, C27           17.4 -> R7
17.5 -> R1                   17.6 -> R6         17.7 -> R5
17.8 -> R19                  17.9 (generic modals) -> F6 (hedge to
                                evidence; "can" without a condition is a
                                missing bound, state it or hedge honestly)
17.10 -> R15                 17.11 -> C5, R11
II.A vocabulary bans -> Appendix A (bank, not ban)
II.B phrase bans -> R3, R8, S2, R12
II.C structural -> R10, S1, R20, R21
II.D posture -> F6, R9, R18, F3
User preferences -> R25 to R28
Tier 0 -> band F.  Tiers 1 to 3 -> band C.  Tiers 4 to 5 -> band C except
verbs and words (band S).  Part I over Part II -> F over C over S.

═══════════════════════════════════════════════════════════════
APPENDIX D. TOOLS
═══════════════════════════════════════════════════════════════

D1  Review process (adapted from blader/humanizer v3.1), in two passes.

    Structural pass first. Write one line per paragraph stating its single
    point (the C12 test); a paragraph that needs two lines is two
    paragraphs, or one too many. Read the lines as a sequence against the
    hourglass and OCAR (C4) and look for three shapes: one argument split
    across paragraphs with its reason restated in each (merge them); a
    cross-cutting paragraph sitting inside a sequence of parallel steps
    (move it before or after the sequence); a general method restated in
    every instance (state it once, then let each instance carry only what
    is specific to it). Check that every object the argument depends on is
    introduced before it is used. Flag as
      [ID] paragraph N: problem -> move / merge / split
    These moves change no claim, so fidelity (F3) is never a reason to skip
    them. A sentence-level pass that starts before this one will polish
    paragraphs that should not exist.

    Sentence pass second. Read the whole passage once and mark every
    pattern, strongest first, including paragraph-scale shapes. Rewrite
    keeping every supported claim. Then check that no fact, number, unit,
    name, citation, chronology or claim strength was added or lost; shape
    edits lose these most often. Then re-check for the patterns that
    survive rewrites: R1, R2, R19, R25, R27. Count colons, semicolons,
    dashes and short sentences before and after; if the counts moved away
    from the sample's, the revision added the editor's voice (P8a). Within
    this pass, prefer the smallest change that fixes the reading problem.

D2  Parse-level checks. P1, P3, P4 and P5 are detectable with a spaCy
    dependency parse (Clark et al. 2026, Appendix B). A reviewer agent may
    run them; a flag from a parser is a prompt, not a verdict.

D3  Local rewriter. ~/projects/humanizer holds a 12B Gemma-4 fine-tune that
    rewrites text toward a casual, uneven register (serve.sh, then
    humanize.py). It is an option for two uses only: breaking a draft open
    when it has calcified, and text that should sound informal (emails,
    cover letters, talk abstracts). It changes meaning about one time in
    ten and introduces typos, so every output is proofread against the
    source and never used for Methods or Results without that check.

D4  Detectors and human judgment. Do not report a detector score or invent
    an AI probability. People who use LLMs daily detect model prose at about
    90 percent; the rest are near chance (Russell et al. 2025). The target
    is a reader who understands, not a detector that passes.
