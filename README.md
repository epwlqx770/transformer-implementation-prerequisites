# Learn Transformers From Scratch: What You'll Actually Build, the Prerequisites Nobody Lists, and the Free Resources Worth Your Time (Plus When a Paid Course Makes Sense)

Building a transformer from scratch means reimplementing "Attention Is All You Need" (Vaswani et al., 2017) component by component: embeddings, positional encoding, multi-head attention, the encoder-decoder stack, and a training loop. If you already know PyTorch, that's realistically a weekend-to-two-weeks project. If you don't, budget a month or more to fill the gaps first. This article covers what the build actually involves, what you need to know before starting, which free walkthroughs hold up, and where a structured paid option fits in.

**Quick take:** the free resources below are genuinely enough for the from-scratch build itself, so start there if that's your only goal. A paid course earns its price when you want structured grounding in how modern AI systems actually work, plus the interview prep that turns the knowledge into job offers. AlgoMonster is the structured option in that lane, with Pro currently shown around **$99/year** on its pricing page. One honest caveat up front: it does **not** have a line-by-line "code a transformer" course. Its relevant pieces are LLM Fundamentals, Agentic Workflows, and AI Coding Interview practice, wrapped in a coding-interview prep platform. 👉 [See AlgoMonster's current plans and what's included](https://algo.monster/subscribe?fpr=li69)

## What "from scratch" actually means

The architecture from the 2017 paper has a fixed set of parts, and every serious from-scratch tutorial builds the same list:

- Input embeddings
- Positional encoding
- Multi-head self-attention, including Scaled Dot-Product Attention
- Masking (a padding mask, plus a look-ahead mask that stops the decoder from "seeing" future tokens)
- Add & Norm (residual connections plus layer normalization)
- Position-wise feed-forward networks
- Encoder-decoder attention (cross-attention)
- The final linear/softmax output layer

There are two mainstream paths, and they teach different things. The first is a full encoder-decoder translation model, which forces you to understand cross-attention and sequence-to-sequence generation. The second is a decoder-only GPT-style language model, which skips the encoder entirely and is closer to what GPT, and most current LLMs, actually are. Many courses cover both and compare where BERT (encoder-only), GPT (decoder-only), and T5 (encoder-decoder) fit.

## What you need to know before starting

The from-scratch tutorials assume these and won't teach them. Check yourself against this list before committing time:

- **Python:** classes, functions, data structures, basic control flow
- **Deep learning fundamentals:** layers, activation functions, forward and backward propagation, Cross-Entropy loss, Adam
- **PyTorch:** tensor operations, `torch.nn.Module`, `nn.Linear`, `nn.Embedding`, autograd and `.backward()`, and a basic training loop (optimizer steps, zeroing gradients)
- **Linear algebra:** vector and matrix operations, especially the dot product. Understanding tensor shapes is the single most cited stumbling block
- **Calculus:** a conceptual grasp of derivatives and gradients. You won't compute them by hand; you need the intuition behind backpropagation

If three or more of these feel shaky, spend a week on each gap before touching the architecture. Diving in anyway is the most common way people abandon the project.

## The build itself: what you'll actually implement

The details are what make this concrete, so here's what a typical run-through looks like, using the numbers from the most-followed free walkthroughs.

The translation-model path (a PyTorch video walkthrough published in May 2023 builds an English-to-Italian model on the Opus Books dataset, a corpus of sentences taken from famous books) uses these settings:

- **d_model = 512.** Embeddings are created with `nn.Embedding(vocab_size, d_model)`, and the output gets multiplied by `math.sqrt(d_model)` before anything else touches it. Most people forget this scaling step and then wonder why training stalls.
- **Feed-forward width dff = 2048**, two linear layers with dropout in between.
- Positional encoding uses the paper's two sinusoidal formulas, even positions for one, odd positions for the other. In practice the calculation is done in log space for numerical stability.
- Layer normalization has learnable parameters, a multiplicative term and a bias term, plus a small epsilon to avoid dividing by zero.
- Multi-head attention feeds the same input in three times, as query, key, and value. Each head produces a smaller matrix, heads get concatenated, and a final weight matrix projects the output back to seq_len × d_model.

The GPT-style path starts earlier, at tokenization, and this is where one of the more interesting numbers lives. English has more than a million words, new words keep appearing, and giant vocabularies are expensive to compute with, while raw characters carry no semantic meaning. Byte Pair Encoding solves this by starting from characters and merging the most frequent pairs repeatedly. One notebook-style GitHub repo runs BPE on the complete works of Shakespeare with 4,000 merges and gets 3,813 tokens, a final vocabulary of 3,815 including special unknown and padding tokens. GPT models cover essentially all of written English with a vocabulary of just 50,257.

Positional encoding comes with its own design requirements worth memorizing, because interviewers ask about them: a unique encoding per time step, consistent distances between any two positions across sequences of different lengths, values that stay bounded and generalize to longer sentences, and determinism. One nuance the tutorials rarely spell out: many modern models use learnable positional encodings instead of the paper's sinusoidal ones, and the learned encodings often end up looking similar. Research on pretrained position embeddings also found that transformer encoders learn mostly local position information, while decoders trained for autoregressive language modeling learn absolute positions. If you build the GPT path, that distinction becomes visible rather than abstract.

A complete run-through ends with training code, inference code, and attention-score visualization, which is where the concepts finally click: you can literally see which tokens each head attends to.

## The free resources, and how they differ

Four free options cover this ground well, each with a distinct style:

- **A full PyTorch video walkthrough (May 2023):** builds the translation model end to end, from model code to training, inference, and attention visualization. Best if you learn by following along in an IDE. Roughly an hour-plus of build-along.
- **A Medium series (started April 2025):** 11 parts, Part 0 through Part 10, moving from embeddings and attention through Add & Norm, the encoder, the decoder, full assembly, training, and greedy decoding, with an optional part on beam search and sampling. Best if you want short, sequential reading with code per step.
- **A notebook-style GitHub repo:** BPE, positional encoding, self-attention, the transformer block, then BERT and GPT architectures, ending with a trained GPT-2-style language model. Best if you want the densest technical content per page.
- **A 21-chapter text course:** from tokenization to ChatGPT-style alignment, including the three training stages (pre-training, fine-tuning, RLHF) and a comparison of the three architectures. Its distinguishing trick is hand-calculable examples, it uses 6-dimensional toy numbers instead of the real 12,288, so you can verify every calculation with paper and pencil. Best if you want zero gaps in understanding rather than speed.

All four assume the prerequisites above. None of them will teach you PyTorch from zero.

## The part free tutorials skip: what this skill is actually worth

Here's the career reality almost no from-scratch tutorial states plainly: you will never train a frontier-scale model from scratch, because that costs $10 million and up. What you'll actually do in industry is fine-tune existing models, on a budget of roughly $100 to $1,000, or apply other efficient adaptation techniques. Understanding that difference early changes how you study and what you put on your resume.

So why build from scratch at all? Because it's what lets you read the papers without drowning, debug training issues instead of guessing, and answer architecture questions in interviews with specifics rather than vibes. The value is in the understanding, and the from-scratch project is the fastest reliable way to get it.

## Free vs. structured: how to decide

**Choose free-only if:** your goal is narrowly "build a transformer once and understand it," you're comfortable with PyTorch, and you have the discipline to sequence four resources yourself. The materials above are sufficient.

**Consider AlgoMonster if:** you're an engineer or career-switcher whose real deadline is a coding interview, and the transformer knowledge is one piece of a bigger picture. Its Pro content covers Core Patterns (roughly 48 reusable coding patterns), Company Question Banks, AI Coding Interviews, Low-Level Design, a Foundation course, LLM Fundamentals, and Agentic Workflows, plus an AI teaching assistant and a Discord community. The platform was built by a former Google engineer and, per AlgoMonster's own site, has been used by over a million developers.

**Skip it if:** you want a dedicated transformer implementation course with graded exercises. That's not what it sells, and pretending otherwise would waste your money.

## Plans and current pricing

| Plan | Price shown | Billing | What you get | Link |
| --- | --- | --- | --- | --- |
| Free | $0 | — | Flowchart and free lessons; templates, company question banks, and most lessons stay locked | [Start with the Free plan](https://algo.monster/subscribe?fpr=li69) |
| Pro Yearly | ~$99 (shown at 50% off as a "limited-time offer"; AlgoMonster's own blog lists $119) | Annual, auto-renews | All Pro content: Core Patterns, Company Question Banks, AI Coding Interviews, Low-Level Design, Foundation, LLM Fundamentals, Agentic Workflows, plus free updates | [Open the Pro yearly plan](https://algo.monster/subscribe?fpr=li69) |
| Pro Lifetime | One-time payment, listed around $459 earlier in 2026; prices have moved with sales | One-time | Same Pro content, no renewals | [Check the current lifetime price](https://algo.monster/subscribe?fpr=li69) |

A few billing facts you should know before paying, verified against the site and third-party reviews as of late 2026:

- **There is no monthly plan.** Paid access means paying for at least a year up front.
- **No published refund policy.** The Terms and Conditions page had no refund, cancellation, or renewal section when checked in October 2026; the pricing page only says "Cancel or upgrade anytime." On AlgoMonster's own forum, one user got a refund by emailing support@algo.monster, and another reported that address never replied.
- **Renewals have bitten people.** Cancelling stops the next billing period but doesn't refund a charge already taken. If you buy yearly, set a calendar reminder before the renewal date.
- **Prices move.** A third-party breakdown from March 2026 listed the yearly plan anywhere from $119 to $299 depending on seasonal sales, and the current 50%-off banner has no end date. Treat whatever price you see as that day's price. Specialized partner courses, such as Quant SWE Interview Prep, are sold separately.

## FAQ

**Do I need calculus?** Conceptual understanding only: what a derivative is and what a gradient means for backpropagation. You won't differentiate anything by hand.

**Should I build encoder-decoder or GPT-style first?** The translation model is the better first project because it covers every component, including cross-attention, which is the piece the decoder-only path never touches. Do the GPT-style model second if you have time.

**Are the free resources really enough?** For the build, yes. What they don't give you is sequencing, verification of your understanding, or the surrounding interview preparation. That's the actual trade-off you're paying for with a structured platform, so judge it on that, not on whether the transformer content alone justifies the price.

## Where to start, concretely

If you're prepping for interviews on a timeline: do the video walkthrough first (it's the fastest complete build), then the 21-chapter course for the parts that stayed fuzzy, and use AlgoMonster for the patterns and question banks that get you through the actual interviews. 👉 [Check AlgoMonster's current Pro pricing and included courses](https://algo.monster/subscribe?fpr=li69)

If you're learning for understanding alone: the four free resources above are your whole plan, in the order listed.

Either way, one last check before any payment: confirm the price on the checkout page at that moment, and if you go yearly, put the renewal date in your calendar the same day.
