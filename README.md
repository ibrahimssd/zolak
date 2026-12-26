# زولك · Zolak

Zolak is a chatbot for Sudanese students and newcomers in Germany. You ask in Sudanese Arabic, and it answers in
Sudanese Arabic from what members of the WhatsApp group «طلاب السودان في ألمانيا» have shared about visas, the
blocked account (Sperrkonto), residence permits, university admission, jobs and housing.

**Try it:** https://ibrahimssd.github.io/zolak/

> Answers are community experience, not legal advice. Rules and fees change, so check with the embassy, the
> Ausländerbehörde or your university before you act on them.

## Why

New students ask the same questions over and over: how long the security clearance takes, whether the Sperrkonto
can be paid in instalments, where to renew a Sudanese passport. The answers are already in the group, but they are
buried in thousands of messages and many of them are out of date. Zolak collects them, answers in the dialect people
actually write in, tells you when the information was shared, and says so when the group never discussed your
question.

## How it works

Offline, on our own server:

1. The WhatsApp export (July 2021 to December 2026, about 40,000 messages) is anonymized before anything else
   happens: names, phone numbers, emails, account numbers and private links are removed.
2. Messages are grouped into questions and their replies (7,725 answered questions), plus 936 long informative posts.
3. A large open model (Qwen3-235B, running locally) turns each thread into a short question and answer. It then
   checks every claim against the original discussion and removes what the discussion doesn't support; 3,250 entries
   are kept. When a new export arrives, discussions that haven't changed keep their earlier entries and only new or
   changed ones go to the model again.
4. Questions that keep coming back get one summary each (479 summaries): what most people said, where they
   disagreed, and when. Each broad topic (visa, Sperrkonto, recognition of documents, ...) also gets a short guide
   (51 guides). Summaries and guides are searched like any other entry; they never replace an exact match.
5. A dialect normalizer replaces Egyptian, Gulf and formal forms with Sudanese ones.

When you ask a question:

1. Search finds the two most relevant entries. It combines an embedding model (bge-m3, fine-tuned on how members
   actually phrase their questions) with keyword search, which matches German terms like Sperrkonto exactly.
2. Zolak-ALLaM-7B, an ALLaM-7B model fine-tuned to answer only from those two entries, writes the answer in
   Sudanese Arabic and says when the information is from. If the entries don't answer the question, it says the group
   hasn't discussed it.
3. Before the answer is shown, links that aren't in the entries are removed and the dialect normalizer runs again.

```
Browser ─► GitHub Pages (web/) ─► Hugging Face Space, CPU (space/): finds the two entries
                                      └─► private ZeroGPU Space (space_gpu/): Zolak-ALLaM-7B writes the answer
```

## How well it works

We tested it on two sets of questions it had never seen, and the teacher model graded every answer:

- **Set A, 564 questions:** 129 held-out questions from the group, each also reworded three ways (formal Arabic,
  casual Sudanese, and Arabic mixed with German or English), plus 50 questions the group never answered.
- **Set B, 480 questions:** 120 discussions from the newest and oldest parts of the export, each asked as written,
  in casual Sudanese, as a few keywords, and in Arabizi (Arabic in Latin letters).

| | Set A | Set B |
|---|---|---|
| Answers with no claim that the entries don't support | 90% | 93% |
| Correct against the reference answer (partly correct counts half) | 84% | 84% |
| Answers that name an office the entries don't mention | 0.8% | 1.1% |
| Answers with non-Sudanese dialect forms | 0.2% | 0.4% |

The weak spots:

- Questions written in Arabizi ("3ayez a3rif ...") are answered correctly only 58% of the time; search often misses
  the right entry for them.
- Many topics were discussed several times, and search sometimes picks a similar discussion that answers a slightly
  different question.
- When the two entries are on the right topic but don't actually answer the question, Zolak sometimes answers anyway
  instead of saying it doesn't know (35 of 100 such cases in set A).

The grader is a model, not a person, so feedback from students is the check that matters most.

## Feedback

Every answer has 👍 and 👎. After a 👎 the page asks «أها الصح شنو؟» ("so what's right?"), and the student can write
or say the correct answer from their own experience. Students can also share an experience or correct something
without asking a question first («شارك تجربتك», "share your experience").

Questions, corrections and experiences can all be spoken: 🎤 records up to a minute for a question and three
minutes for the forms. A private speech Space (`space_asr/`, Omnilingual ASR on ZeroGPU) turns the recording into
text, and the text appears in the box so the student can check and edit it before sending. Only the text is sent;
the recording is deleted on both Spaces right after transcription. Before the text is shown, the gateway
(`space/asr_fix.py`) writes German office terms that the speech model spells in Arabic letters («الاوسلندا»,
«شبير كونتو») the way the knowledge base writes them (Ausländerbehörde, Sperrkonto), and gives a few words their
Sudanese spelling («كتير», «عندو»). Typed questions get the same German-term step (not the spelling one), so
«الأنملدونق» finds the entries about Anmeldung. `python -m src.asr.evaluate` measures speech recognition on public
Sudanese test sets: on TV speech it gets 42.5% of words wrong on the speaker-disjoint test split of the Sudanese
dialect speech corpus and 40.3% on OOOK-Eval, where the published result for Whisper large-v3 is 67.9% and 59.3%.

Everything goes to a private dataset: ratings and corrections in `data/`, shared experiences in `experiences/`.
`python -m src.ingest.contrib` anonymizes them (and transcribes and deletes any voice notes in `voice/` sent by
earlier versions of the page). Official contacts (an embassy's, a visa office's or a university's phone number or
email) are kept, while private numbers, emails and names are removed. The result helps improve the model and the
knowledge base.

## Privacy

- This repository holds code only. The chat export never leaves the processing server; only the anonymized
  knowledge base and the models are uploaded, to private Hugging Face repositories.
- `tests/test_pii_leak.py` checks every data file for phone numbers, emails, IBANs and member names, and the upload
  script refuses to publish anything that fails.
- CI runs `scripts/pii_scan.py` on every push, so chat lines or personal data can't end up in the repository.
- Feedback stores the question, the answer, the rating, the IDs of the two entries used and, if given, the
  correction. A shared experience stores the text and the topic and month the student picked. Spoken input is
  turned into text and the recording is deleted at once; it is never stored. (Voice notes sent by earlier
  versions of the page stay in the private dataset only until they are transcribed, then they are deleted
  together with their stored files.) No IP address or user information is stored; the limit on how much one visitor can
  send per hour is counted in memory and never saved.

## Cost

About €10 a month for a Hugging Face PRO subscription. The page and the search run on free hosting (GitHub Pages
and a free CPU Space), and answers are generated on ZeroGPU, which PRO includes. Nothing is billed per use. The
trade-off is speed: an answer usually takes a few seconds, but when several people ask at once they are answered one
after another.

## Repository layout

| Folder | Contents |
|---|---|
| `src/ingest/` | Parsing the export, anonymization, filtering, question threads, distillation with the teacher model |
| `src/rag/` | Link repair, the claim-by-claim audit, summaries, dialect normalization, embedder fine-tuning, the search index |
| `src/train/` | Training data, LoRA fine-tuning, evaluation, the dialect meter |
| `src/asr/` | Speech recognition for the group's voice notes (Omnilingual ASR) and its evaluation |
| `space/` | The public Space: search, prompt, dialect and link filters, feedback, shared experiences, speech to text |
| `space_gpu/` | The private GPU worker that runs the model |
| `space_asr/` | The private speech worker: a recording in, text out, nothing kept |
| `web/` | The chat page served by GitHub Pages |
| `scripts/` | Environment setup, preprocessing, deployment, the privacy scan |
| `tests/` | Unit tests and the leak test |

## Running the pipeline

For maintainers with access to the export. The top of each script says which environment it expects.

```bash
scripts/make_venvs.sh                      # once per machine
source scripts/env.sh                      # caches, models and data on large storage

scripts/preprocess.sh export.txt           # parse, anonymize, filter, threads, leak test
python -m src.ingest.reuse_previous --prev <snapshot of the previous run>   # new export: reuse unchanged threads
python -m src.ingest.distill               # teacher: threads → questions and answers
python -m src.ingest.postprocess           # quality gates, de-duplication, held-out test split
python -m src.rag.fix_links                # repair and check every link
python -m src.rag.audit_kb                 # teacher: check each entry against its discussion
python -m src.rag.build_summaries --kb data/processed/kb_audited.jsonl
python -m src.rag.sudanize_kb              # dialect normalizer over the knowledge base
python -m src.rag.build_index --kb data/processed/kb_group.jsonl
python -m src.ingest.paraphrase_kb         # teacher: rewordings and unanswerable questions
python -m src.rag.finetune_embedder train --out $ZOLAK_MODELS/zolak-embed-v1
python -m src.rag.build_guides             # teacher: one short guide per broad topic
python -m src.rag.build_index --kb data/processed/kb_group_guides.jsonl --no-summary-swap \
    --embed-model $ZOLAK_MODELS/zolak-embed-v1 --embed-repo <user>/zolak-models
python -m src.train.make_sft_data          # teacher: answers written from the retrieved entries
python -m src.train.sft_lora              # LoRA fine-tune of ALLaM-7B, merged into $ZOLAK_MODELS/zolak-allam
python -m src.train.eval_rag prep          # then: gen --name zolak --model $ZOLAK_MODELS/zolak-allam, judge --names zolak
python -m src.train.new_topic_tests make   # set B: questions about discussions a new export adds

python scripts/deploy_hf.py --step embed   # fine-tuned embedder (private)
python scripts/deploy_hf.py --step weights --model-subdir zolak-allam
python scripts/deploy_hf.py --step data    # search index, only after the leak test passes
python scripts/deploy_hf.py --step gpu --model-subdir zolak-allam
python scripts/deploy_hf.py --step space --model-subdir zolak-allam

python -m src.ingest.contrib               # students' shared experiences and corrections from the page:
                                           # transcribe, anonymize, then delete the recordings
python -m src.asr.evaluate                 # speech-to-text error rates on Sudanese test sets (data/raw/asr_eval/)
```
