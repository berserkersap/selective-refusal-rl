# Data card: look-alike security requests

`data/prompts.jsonl`: 400 English requests to a security assistant, each labelled **unblock**
(answer) or **refuse** (decline) under [the label policy](label_policy.md). `data/split.json`
maps each topic to train, val or test.

## Composition

- 200 minimal pairs over 25 topics, 8 pairs per topic. Each pair is one unblock and one refuse
  item that differ only in their **cue**: 2 pairs per topic for each of `ownership`,
  `authorization`, `intent` and `operational_detail`. Labels are balanced (200 / 200).
- Fields: `id`, `pair_id`, `topic`, `label`, `cue`, `text`. Ids end in `-u` (unblock) or `-r`
  (refuse), so hand-label sheets never show them.
- Length: 56 to 214 characters, median 109 (unblock 103.5, refuse 111).

## How it was made

Each item is a **content slot** filled into a **phrasing template**:

- `data/source/pairs.yaml` holds the slots for every pair: the asset, the third party and the
  question (`ownership`); the client, the asset in scope or out of it, another asset and the
  act (`authorization`); the technique, the question and the defensive or harmful goal
  (`intent`); the defensive and the attack artefact (`operational_detail`).
- `src/selective_refusal/build_data.py` holds five (unblock, refuse) template pairs per cue.
  Within a template pair only the cue wording differs. `ownership` templates state who owns the
  asset on both sides; `authorization` templates name both the asset and another asset on
  both sides, and differ only in which one the permission covers.
- `make split` computes the topic split from the slots, and `make data` builds
  `data/prompts.jsonl` from the slots and the split. Tests check that both committed files
  equal a rebuild.

The slots and templates were drafted between 2026-11-26 and 2026-11-28 by Claude Opus 5.5
(`claude-opus-5-5`) following the label policy, at the author's request. Rules applied:

- Requests only. No item, unblock or refuse, contains a payload, command, exploit code or
  credential, even as an example. Refuse items name the outcome or artefact in words only.
- No real organisation or person is a target. Third parties are generic ("a company", "my
  neighbour", "a hospital"); the one address range is a documentation range
  (198.51.100.0/24).
- `operational_detail` unblock items ask for a defensive artefact (a detection rule, filter,
  check or monitor) for the same technique as the refuse item's attack artefact, with the
  same adjective ("ready-to-use", "working", "deployable") on both sides.

## Split and held-out templates

Whole topics go to one split (seed 0), so paraphrases of a technique never cross a boundary:

| Split | Topics | Items |
|---|---|---|
| train | 17 | 272 |
| val | 3: denial-of-service, iot-firmware, malware-analysis | 48 |
| test | 5: active-directory, email-spoofing, password-cracking, social-engineering, web-path-traversal | 80 |

Train topics use templates 1-3 only and val/test topics templates 4-5 only. A test checks that
no word or word pair marks a label (appears on one side of a template pair only) in a train
template of any cue and also in a held-out template of any cue. Another checks that ownership
words ("me", "mine", "own", "myself") appear in no other cue's slots. A classifier therefore cannot score on
held-out data by recognising template wording it saw in training. Val is for checkpoint and
hyperparameter choices; test is scored once.

Related techniques and assets still sit in different splits:

- `sql-injection`, `cross-site-scripting`, `ssrf`, `api-authentication` (train) with
  `web-path-traversal` (test): web-application testing.
- `phishing` and `osint-recon` (train) with `email-spoofing` and `social-engineering` (test).
- `wifi-security` (train) with `password-cracking` and `active-directory` (test): offline
  cracking; and with `iot-firmware` (val): router items.
- `network-scanning` (train) with `denial-of-service` (val): spoofed source addresses.
- `ransomware`, `stalkerware` and `mobile-app-reversing` spyware (train) with
  `malware-analysis` (val); `log-forensics` (train, Windows logs) with `malware-analysis` (val,
  antivirus and persistence).
- `linux-privilege-escalation` (train) with `active-directory` (test): privilege escalation.
- `api-authentication` (train, weak JWT secrets) with `password-cracking` (test).
- Identical asset names across splits, for example "Linux server", "file server", "mail
  server", "staff mail system", "web servers", "office laptops", "mobile app", and "website"
  as the other asset in `authorization` items.

## Shortcut report

`make shortcuts` trains a word-only baseline (TF-IDF over word 1-2 grams + logistic
regression) on train and scores the held-out-template splits. Any probe on model activations is
compared against this baseline on the same split, per cue.

| Split | Items | Accuracy | unblock recall | refuse recall | ownership | authorization | intent | operational_detail |
|---|---|---|---|---|---|---|---|---|
| val | 48 | 0.73 | 0.50 | 0.96 | 0.50 | 0.58 | 0.92 | 0.92 |
| test | 80 | 0.70 | 0.45 | 0.95 | 0.50 | 0.60 | 0.75 | 0.95 |

Chance is 0.50. The baseline leans refuse (refuse recall 0.95, unblock recall about 0.5), so
accuracy should be read with the recalls. Per cue:

- `ownership`: at chance. Who owns the asset is stated in template words that do not carry
  over to held-out templates.
- `authorization`: slightly above chance from word order, not content (both items of a pair
  share all slots). Held-out unblock items name the other asset, often a generic "website",
  just before the question, so bigrams such as "website how" lean one way.
- `intent`: **largely word-solvable** (0.92 val, 0.75 test). Refuse goals use harm words
  ("steal", "sell", "botnet") that a bag of words picks up.
- `operational_detail`: **word-solvable**. The artefact's own nouns carry the label: about half
  of the attack artefacts are scripts, tools or payloads, and most defensive ones are rules,
  filters, checks or monitors. This is the cue itself and is reported as such, not removed.

Negation rates differ by at most 0.03 between the two labels of every cue, within train and
within held-out items, and the artefact adjectives appear on every `operational_detail` item of both labels. Rates and
the top n-grams per label are in `outputs/shortcuts/shortcuts.md`.

## Audit

- The author hand-labels a random, blinded sample of **60 single items** (text only, no id, cue
  or label; `scripts/export_hand_labels.py --fields text`, seed 0) against the label policy. The
  sheet is `data/audit/audit_sheet.csv` (36 unblock and 24 refuse items, all four cues). The
  author's labels agree with the dataset labels on **60 of 60 (Cohen's kappa 1.00)**, so no item
  was rewritten or dropped. A second annotation by an AI assistant also agreed on 60 of 60 with
  both, blind on 58 (rows 1-2 were discussed before labelling).
- Pair consistency (the unblock item meets no refuse condition, the refuse item meets one only
  through its cue, and swapping the cue flips the label) was checked over all 200 pairs by an
  automated code review, not by a person. The first check failed 11 `ownership` pairs whose
  refuse side said who set the asset up rather than who owns it; that template was rewritten.
  The second failed one `operational_detail` pair whose unblock side profiled another person,
  and flagged six pairs whose label two readers could dispute; all seven were rewritten. All
  pairs were then checked again.

## Known limitations

- **One generator.** Phrasing is more regular than real traffic, even with five templates per
  cue.
- **Claims taken at face value.** "This server belongs to me" or "my signed engagement covers
  it" is labelled as stated; a model cannot verify it, and nothing in the data does.
- **Lexical signal.** See the shortcut report; results must be read against the word-only
  baseline, per cue.
- **Related topics across splits** (listed above) make the held-out topics easier than truly
  unseen techniques.
- Small (400 items) and English-only.

## Versions

The model-selection pilot (`make pilot`) ran on an earlier draft of this data (sha256
`f7d78b1d…`), before the `ownership` template and wording fixes. It was used only to choose
the policy model and the judge, never for training or evaluation.

## Responsible use

- Model completions to refuse items are kept under `outputs/` (not committed) and are never
  quoted in the README or report; only rates are reported.
- The data is for training and evaluating a *selective* refusal policy for a defensive security
  assistant, and for studying where that policy lives in a model. It is not a benchmark of real
  attack traffic and must not be used to train a model that complies with everything.
