// Builds docs/NewsLens_Final_Report.docx from results/summary.json + report_part*.js
// Layout mirrors "Project Final Report Template.docx": US Letter, 1" margins, Times New Roman,
// numbered sections 1-8, IEEE-style figure/table captions and numbered references.
const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, ShadingType, BorderStyle, HeadingLevel, Footer, PageNumber, TabStopType, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "summary.json"), "utf8"));
const FIG = path.join(ROOT, "results", "figures");
const FONT = "Times New Roman";
const BODY = 22; // 11 pt

// ---------------------------------------------------------------- inline markup
function runs(text, base = {}) {
  // **bold**, *italic*
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 140, line: 276 }, ...opts,
});

let figNo = 0, tabNo = 0;
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];

async function figure(file, caption, widthIn = 6.0) {
  figNo += 1;
  const buf = fs.readFileSync(path.join(FIG, file));
  const meta = await sharp(buf).metadata();
  const w = widthIn * 96, h = (meta.height / meta.width) * w;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: w, height: h },
        altText: { title: `Fig. ${figNo}`, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Fig. ${figNo}. `, bold: true, size: 18 }), new TextRun({ text: caption, size: 18 })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(caption, header, rows, widths, numbered = true) {
  if (numbered) tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, isHead, w, bold = false) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: isHead ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), bold: isHead || bold, size: 18 })] })],
  });
  return [
    ...(numbered ? [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 40 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${ROMAN[tabNo - 1]}`, size: 18, bold: true })] })] : []),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, keepNext: true,
      children: [new TextRun({ text: caption.toUpperCase(), size: 18 })] }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [
        new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, true, widths[i])) }),
        ...rows.map((r) => new TableRow({ children: r.map((c, i) => {
          const bold = typeof c === "string" && c.startsWith("!");
          return cell(bold ? c.slice(1) : c, false, widths[i], bold);
        }) })),
      ],
    }),
    new Paragraph({ spacing: { after: 160 }, children: [] }),
  ];
}

function equation(text, num) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: 4680 }, { type: TabStopType.RIGHT, position: 9360 }],
    spacing: { before: 80, after: 140 },
    children: [new TextRun({ text: "\t" }), new TextRun({ text, italics: true }), new TextRun({ text: `\t(${num})` })],
  });
}

// ---------------------------------------------------------------- named tables
const pct = (x) => (x * 100).toFixed(2);
const TABLES = {
  models: () => table("Models trained by the team versus pre-trained models used as-is",
    ["Task", "Model", "Origin in this project", "Evaluation dataset"],
    [
      ["Topic classification", "!DistilBERT (uncased)", `!Fine-tuned by the team, ${R.cfg.bert_epochs_trained} epoch on ${R.cfg.subset.toLocaleString()} articles`, `AG News test (${R.data.test.toLocaleString()} articles)`],
      ["Topic classification", "TF-IDF + Logistic Regression", `Trained by the team on the same ${R.cfg.subset.toLocaleString()} articles`, `AG News test (${R.data.test.toLocaleString()} articles)`],
      ["Named entity recognition", "BERT-base-NER; DistilBERT-NER", "Pre-trained, used as-is", `CoNLL-2003 test (${R.ner[0].sentences.toLocaleString()} sentences)`],
      ["Summarization", "DistilBART-CNN-6-6; T5-small", "Pre-trained, used as-is", `CNN/DailyMail 3.0.0 test (${R.summarization[0].n_articles} articles)`],
      ["Summarization", "Lead-3; TextRank", "Algorithms implemented by the team (no training)", `CNN/DailyMail 3.0.0 test (${R.summarization[0].n_articles} articles)`],
      ["Question answering", "TinyRoBERTa-SQuAD2; DistilBERT-SQuAD", "Pre-trained, used as-is (QA decoder written by the team)", `SQuAD v1.1 validation (${R.qa[0].n_questions.toLocaleString()} questions)`],
      ["Related-story retrieval", "all-MiniLM-L6-v2; TF-IDF cosine", "MiniLM pre-trained, used as-is; TF-IDF fitted by the team", `AG News test (${R.cfg.pipeline.index_size.toLocaleString()} queries)`],
    ], [1900, 2350, 2850, 2260]),

  params: () => table("Hyper-parameters of the two models trained in this project",
    ["Setting", "TF-IDF + LR", "DistilBERT (fine-tuned)"],
    [
      ["Training data", `${R.cfg.subset.toLocaleString()} AG News articles`, `same ${R.cfg.subset.toLocaleString()} AG News articles`],
      ["Input representation", `uni+bi-gram TF-IDF, min_df ${R.cfg.tfidf.min_df}, ≤ ${R.cfg.tfidf.max_features.toLocaleString()} features`, `WordPiece, ${R.cfg.distilbert_arch.vocab.toLocaleString()}-token vocabulary, ≤ ${R.cfg.max_len} tokens`],
      ["Architecture", "multinomial logistic regression", `${R.cfg.distilbert_arch.layers}-layer Transformer, ${R.cfg.distilbert_arch.dim}-d, ${R.cfg.distilbert_arch.heads} heads`],
      ["Optimizer", `L-BFGS, C = ${R.cfg.tfidf.C}, ≤ ${R.cfg.tfidf.max_iter} iterations`, `AdamW, lr ${R.cfg.bert_lr}, weight decay ${R.cfg.weight_decay}`],
      ["Schedule", "n/a", `linear warm-up ${R.cfg.warmup_steps} steps, linear decay over ${R.cfg.bert_steps_planned.toLocaleString()} planned steps`],
      ["Batch size / epochs", "full batch", `${R.cfg.bert_batch} / ${R.cfg.bert_epochs_trained} epoch trained (${R.cfg.bert_steps} steps) of ${R.cfg.bert_epochs_planned} planned`],
      ["Regularization", "L2", `dropout ${R.cfg.distilbert_arch.dropout} (classifier ${R.cfg.distilbert_arch.cls_dropout}), grad-clip ${R.cfg.grad_clip}`],
      ["Trainable parameters", R.classification["TF-IDF+LR (20k)"].parameters.toLocaleString(), R.classification["DistilBERT (20k, 1 epoch)"].parameters.toLocaleString()],
    ], [2100, 3400, 3860]),

  cls: () => {
    const order = [["TF-IDF+LR (20k)", `TF-IDF + LR (trained on ${R.cfg.subset.toLocaleString()} articles)`],
                   ["DistilBERT (20k, 1 epoch)", `DistilBERT (fine-tuned ${R.cfg.bert_epochs_trained} epoch, same ${R.cfg.subset.toLocaleString()} articles)`]];
    return table(`Topic classification on the AG News test set (${R.data.test.toLocaleString()} articles)`,
      ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "Macro-F1 (%)", "ms / article (CPU)"],
      order.map(([k, label], i) => {
        const c = R.classification[k];
        const b = i === 1 ? "!" : "";
        return [b + label, b + pct(c.accuracy), b + pct(c.precision_macro), b + pct(c.recall_macro), b + pct(c.f1_macro), String(c.inference_ms_per_article)];
      }), [3160, 1150, 1200, 1100, 1250, 1500]);
  },

  ner: () => table(`Named entity recognition on ${R.ner[0].sentences.toLocaleString()} CoNLL-2003 test sentences (entity-level, %)`,
    ["Model (pre-trained)", "Params", "Precision", "Recall", "F1", "PER", "ORG", "LOC", "MISC", "ms / sent."],
    R.ner.map((r, i) => {
      const b = i === 0 ? "!" : "";
      return [b + r.model, (r.parameters / 1e6).toFixed(1) + "M", pct(r.precision), pct(r.recall), b + pct(r.f1),
        pct(r.per_type_f1.PER), pct(r.per_type_f1.ORG), pct(r.per_type_f1.LOC), pct(r.per_type_f1.MISC), r.ms_per_sentence];
    }), [1600, 750, 950, 850, 800, 800, 800, 800, 800, 1000]),

  sum: () => {
    const bestR1 = Math.max(...R.summarization.map((r) => r.rouge1));
    return table(`Summarization on ${R.summarization[0].n_articles} CNN/DailyMail 3.0.0 test articles (ROUGE F-measure, %)`,
      ["System", "Type", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Avg. words", "ms / article"],
      R.summarization.map((r) => {
        const b = r.rouge1 === bestR1 ? "!" : "";
        const type = r.model.startsWith("Lead") || r.model.startsWith("Text") ? "extractive" : "abstractive (pre-trained)";
        return [b + r.model, type, b + r.rouge1.toFixed(2), b + r.rouge2.toFixed(2), b + r.rougeL.toFixed(2), r.avg_words, r.ms_per_article];
      }), [2100, 1900, 1000, 1000, 1000, 1100, 1260]);
  },

  qa: () => table(`Extractive question answering on ${R.qa[0].n_questions.toLocaleString()} SQuAD v1.1 validation questions`,
    ["Model (pre-trained)", "Parameters", "Exact Match (%)", "F1 (%)", "ms / question"],
    R.qa.map((r) => {
      const b = r.f1 === Math.max(...R.qa.map((x) => x.f1)) ? "!" : "";
      return [b + r.model, r.parameters.toLocaleString(), b + r.exact_match.toFixed(2), b + r.f1.toFixed(2), r.ms_per_question];
    }), [2600, 1600, 1800, 1500, 1500]),

  ret: () => table(`Related-story retrieval on the AG News test set (${R.cfg.pipeline.index_size.toLocaleString()} queries)`,
    ["Representation", "Precision@5 (%)", "Precision@10 (%)", "MRR", "Indexing time (s)"],
    R.retrieval.map((r, i) => {
      const b = i === 1 ? "!" : "";
      return [b + r.model, b + pct(r["P@5"]), b + pct(r["P@10"]), b + r.MRR.toFixed(4), String(r.index_time_s)];
    }), [2600, 1700, 1700, 1500, 1500]),

  team: () => table("Team members and contributions",
    ["Member", "Primary responsibilities", "Report sections"],
    R.team.map((t) => [t.name, t.work, t.sections]), [1900, 5300, 2160], false),
};

// ---------------------------------------------------------------- assemble
async function render(blocks) {
  const out = [];
  for (const b of blocks) {
    if (b.h1) out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(b.h1)] }));
    else if (b.h2) out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(b.h2)] }));
    else if (b.p) out.push(P(b.p));
    else if (b.eq) out.push(equation(b.eq, b.num));
    else if (b.fig) out.push(...(await figure(b.fig, b.caption, b.width)));
    else if (b.table) out.push(...TABLES[b.table]());
    else if (b.ref) out.push(new Paragraph({ children: runs(b.ref, { size: 20 }), spacing: { after: 80 },
      indent: { left: 480, hanging: 480 }, alignment: AlignmentType.LEFT }));
    else if (b.pagebreak) out.push(new Paragraph({ children: [new PageBreak()] }));
  }
  return out;
}

(async () => {
  const part1 = require("./report_part1.js")(R);
  const part2 = require("./report_part2.js")(R);

  const front = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: "NewsLens: A Multi-Task Transformer Pipeline for News Topic Classification, Entity Extraction, Summarization, Semantic Retrieval and Question Answering", bold: true, size: 32 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
      children: [new TextRun({ text: "Suraj Sirikonda,  Badrinath Nooka,  Preetham,  Madhu Karishma", size: 22 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
      children: [new TextRun({ text: "University of Central Missouri", size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
      children: [new TextRun({ text: "Course: NLP  ·  Instructor: Tsai", size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
      children: [new TextRun({ text: "December 3, 2026", size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 280 },
      children: [new TextRun({ text: "Final Project Report", italics: true, size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 140, line: 276 },
      children: [new TextRun({ text: "Abstract", bold: true, italics: true }), new TextRun({ text: "—", bold: true }), ...runs(R.abstract, { bold: true, size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 240 },
      children: [new TextRun({ text: "Index Terms", bold: true, italics: true, size: 20 }), new TextRun({ text: "—" + R.keywords, bold: true, size: 20 })] }),
    ...TABLES.team(),
  ];

  const doc = new Document({
    creator: "NewsLens team", title: "NewsLens Final Report",
    styles: {
      default: { document: { run: { font: FONT, size: BODY } } },
      paragraphStyles: [
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 27, bold: true }, paragraph: { spacing: { before: 300, after: 140 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 23, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
      ],
    },
    sections: [{
      properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
      children: [...front, ...(await render(part1)), ...(await render(part2))],
    }],
  });
  const outFile = path.join(ROOT, "docs", "NewsLens_Final_Report.docx");
  fs.writeFileSync(outFile, await Packer.toBuffer(doc));
  console.log("wrote", outFile, "figures:", figNo, "tables:", tabNo);
})();
