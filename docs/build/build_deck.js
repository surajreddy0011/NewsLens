// Builds docs/NewsLens_Presentation.pptx from results/summary.json (structured deck: theme, layouts, sections).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..", "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "summary.json"), "utf8"));
const FIG = path.join(ROOT, "results", "figures");

const THEME = {
  name: "NewsLens Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A37", lt1: "FFFFFF", dk2: "14213D", lt2: "F3F4F6",
    accent1: "0E7490", accent2: "F59E0B", accent3: "9CA3AF", accent4: "60A5FA",
    accent5: "4338CA", accent6: "B45309", hlink: "F59E0B", folHlink: "F59E0B",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "NewsLens: Multi-Task Transformer Pipeline for News Understanding";
pres.author = "Suraj Sirikonda, Badrinath Nooka, Preetham, Madhu Karishma";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ------------------------------------------------------------------ icons
async function icon(name, color = "#FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.6, fontFace: THEME.headFontFace, fontSize: 38, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.1, w: 8.8, h: 0.8, fontFace: THEME.bodyFontFace, fontSize: 17, color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 7.1, h: 0.75, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "NewsLens  ·  NLP Final Project", options: { x: 0.5, y: 5.2, w: 4, h: 0.3, fontSize: 10, color: "6B7280", margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "6B7280", align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT_DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 7.1, h: 0.75, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "9CA3AF", align: "right" },
});

const PRESENTER_COLORS = { "Suraj Sirikonda": HEX.accent1, "Badrinath Nooka": HEX.accent6, "Madhu Karishma": HEX.accent5, "Preetham": "0F766E" };
function presenter(slide, name, dark = false) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.75, y: 0.45, w: 1.75, h: 0.42, rectRadius: 0.21,
    fill: { color: dark ? "FFFFFF" : PRESENTER_COLORS[name], transparency: dark ? 85 : 0 }, line: { type: "none" }, objectName: "Presenter tag" });
  slide.addText(name, { x: 7.75, y: 0.45, w: 1.75, h: 0.42, align: "center", valign: "middle", fontSize: 11, bold: true,
    color: C.background1, margin: 0, isTextBox: true, objectName: "Presenter name" });
}

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: "6B7280",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 9, dataLabelColor: HEX.dk1, legendFontSize: 11,
  titleFontSize: 13, titleColor: HEX.dk1 };
const quiet = () => ({ valGridLine: { color: "E5E7EB", size: 0.75 }, catGridLine: { style: "none" } });

function card(slide, x, y, w, h, fill = HEX.lt2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, objectName: "Card" });
}
function statCard(slide, x, y, w, h, value, label, color, fill = HEX.lt2) {
  card(slide, x, y, w, h, fill);
  slide.addText(value, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: h * 0.55, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color, valign: "bottom", margin: 0, isTextBox: true });
  slide.addText(label, { x: x + 0.15, y: y + h * 0.62, w: w - 0.3, h: h * 0.33, fontSize: 12, color: "4B5563", valign: "top", margin: 0, isTextBox: true });
}
async function iconCircle(slide, x, y, d, iconName, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: "Icon circle" });
  slide.addImage({ data: await icon(iconName), x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, altText: iconName });
}

const cls = R.classification, cfg = R.cfg, env = R.env, arch = R.cfg.distilbert_arch;
const pc = (x, d = 1) => (x * 100).toFixed(d);
const pts = (a, b) => ((a - b) * 100).toFixed(2);
const fmt = (n) => Number(n).toLocaleString("en-US");
const dB = cls["DistilBERT (20k, 1 epoch)"], tB = cls["TF-IDF+LR (20k)"];
const nerB = R.ner[0], nerD = R.ner[1];
const sum = Object.fromEntries(R.summarization.map((r) => [r.model, r]));
const qa = Object.fromEntries(R.qa.map((r) => [r.model, r]));
const ret = R.retrieval;

(async () => {
  // =============================================================== 1 Title (Suraj)
  pres.addSection({ title: "Introduction (Suraj)" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction (Suraj)" });
  s.addImage({ data: await icon("FaNewspaper", "#F59E0B"), x: 0.6, y: 0.65, w: 0.55, h: 0.55, altText: "Newspaper icon" });
  s.addText("NewsLens: one pipeline, five ways to understand the news", { placeholder: "title" });
  s.addText("A multi-task transformer system for topic classification, entity extraction, summarization, related-story search and question answering", { placeholder: "body" });
  const team = ["Suraj Sirikonda", "Badrinath Nooka", "Preetham", "Madhu Karishma"];
  team.forEach((n, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * 2.2, y: 4.35, w: 2.0, h: 0.5, rectRadius: 0.25, fill: { color: "FFFFFF", transparency: 88 }, line: { type: "none" }, objectName: "Team chip" });
    s.addText(n, { x: 0.6 + i * 2.2, y: 4.35, w: 2.0, h: 0.5, align: "center", valign: "middle", fontSize: 13, bold: true, color: C.background1, margin: 0, isTextBox: true });
  });
  s.addText("University of Central Missouri  ·  Course: NLP  ·  Instructor: Tsai  ·  December 3, 2026", { x: 0.6, y: 5.0, w: 8.8, h: 0.3, fontSize: 11, color: "9CA3AF", margin: 0, isTextBox: true });
  s.addNotes("SURAJ: Good morning. We are Suraj, Badrinath, Madhu and Preetham, and our project is NewsLens: a multi-task NLP pipeline that turns any raw news article into a structured news brief. I will introduce the problem, the architecture and the data; Badrinath will cover the classifier we fine-tuned; Madhu will cover entity recognition and summarization; and Preetham will cover question answering, retrieval, the live demo and our conclusions.");

  // =============================================================== 2 Problem (Suraj)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction (Suraj)" });
  s.addText("Readers face more news than they can process", { placeholder: "title" });
  presenter(s, "Suraj Sirikonda");
  const probs = [
    ["FaLayerGroup", "Volume", "One event is covered by hundreds of articles within minutes; skimming headlines misses key facts."],
    ["FaRandom", "Ambiguity", "Keyword rules confuse topics: a tech company's earnings story belongs in Business, not Sci/Tech."],
    ["FaExclamationTriangle", "Trust", "Large generative APIs are costly, send data to third parties and can hallucinate facts."],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.35 + i * 1.2;
    await iconCircle(s, 0.6, y + 0.05, 0.75, probs[i][0], [HEX.accent1, HEX.accent6, HEX.accent5][i]);
    s.addText(probs[i][1], { x: 1.6, y, w: 4.3, h: 0.4, fontSize: 18, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(probs[i][2], { x: 1.6, y: y + 0.4, w: 4.3, h: 0.65, fontSize: 14, color: "374151", margin: 0, valign: "top", isTextBox: true });
  }
  card(s, 6.3, 1.35, 3.2, 3.45, HEX.dk2);
  s.addText("Our goal", { x: 6.55, y: 1.55, w: 2.8, h: 0.4, fontSize: 14, bold: true, color: HEX.accent2, margin: 0, isTextBox: true });
  s.addText("Paste any article and get a trustworthy brief in seconds: topic, entities, summary, related stories and answers, all on a laptop CPU.", { x: 6.55, y: 2.0, w: 2.75, h: 2.6, fontSize: 16, color: C.background1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("SURAJ: The problem we target is information overload. A single story is reported by hundreds of outlets, and readers skim. Keyword systems confuse topics, and big generative APIs are expensive, raise privacy concerns and can invent facts. Our goal was a system that gives a structured, trustworthy brief in seconds using compact transformer models that run on a normal laptop.");

  // =============================================================== 3 Objectives / tasks (Suraj)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction (Suraj)" });
  s.addText("Five NLP tasks, one news brief", { placeholder: "title" });
  presenter(s, "Suraj Sirikonda");
  const tasks = [
    ["FaTags", "Topic", "DistilBERT\nfine-tuned by us", HEX.accent6],
    ["FaUserTag", "Entities", "BERT-base-NER\nPER / ORG / LOC / MISC", HEX.accent1],
    ["FaCompressAlt", "Summary", "DistilBART-CNN\nabstractive", HEX.accent1],
    ["FaLink", "Related", "MiniLM sentence\nembeddings", HEX.accent1],
    ["FaQuestion", "Q&A", "TinyRoBERTa\nspan extraction", HEX.accent1],
  ];
  for (let i = 0; i < 5; i++) {
    const x = 0.5 + i * 1.84;
    card(s, x, 1.35, 1.66, 2.55);
    await iconCircle(s, x + 0.46, 1.55, 0.74, tasks[i][0], tasks[i][3]);
    s.addText(tasks[i][1], { x: x + 0.1, y: 2.45, w: 1.46, h: 0.4, align: "center", fontSize: 17, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(tasks[i][2], { x: x + 0.1, y: 2.9, w: 1.46, h: 0.8, align: "center", fontSize: 12, color: "4B5563", margin: 0, valign: "top", isTextBox: true });
  }
  s.addText([
    { text: "Research questions: ", options: { bold: true, color: HEX.dk2 } },
    { text: "Does fine-tuning beat a TF-IDF baseline on the same data? Are distilled models good enough? Do abstractive summaries beat Lead-3? Do dense embeddings beat TF-IDF for retrieval?" },
  ], { x: 0.5, y: 4.1, w: 9.0, h: 0.85, fontSize: 14, color: "374151", margin: 0, valign: "top", isTextBox: true });
  s.addNotes("SURAJ: NewsLens combines five NLP tasks. Topic classification uses a DistilBERT model we fine-tuned ourselves. The other four use public pre-trained models as-is: a BERT token classifier for entities, DistilBART for summaries, MiniLM sentence embeddings for related stories, and an extractive TinyRoBERTa reader for answers. Every component was compared against at least one alternative, guided by four research questions.");

  // =============================================================== 4 Architecture (Suraj)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction (Suraj)" });
  s.addText("Architecture: shared input, five task heads", { placeholder: "title" });
  presenter(s, "Suraj Sirikonda");
  s.addImage({ path: path.join(FIG, "architecture.png"), x: 0.5, y: 1.15, w: 6.6, h: 6.6 * (R.figsize.architecture[1] / R.figsize.architecture[0]), altText: "NewsLens architecture diagram" });
  const archPts = [
    ["Clean once", "one cleaning function shared by training and inference"],
    ["Modular", "each head is text in, dictionary out, so it can be swapped or evaluated alone"],
    ["Lazy loading", `models load on first use, fitting the ${env.ram_gb} GB laptop`],
  ];
  archPts.forEach((p, i) => {
    s.addText([{ text: p[0], options: { bold: true, color: HEX.dk2, breakLine: true } }, { text: p[1], options: { color: "4B5563" } }],
      { x: 7.35, y: 1.3 + i * 1.2, w: 2.15, h: 1.05, fontSize: 13, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes(`SURAJ: Here is the architecture. An article is cleaned once with the same function used during training, then sent to five independent modules. Their outputs are merged into one news brief. Each module has a simple text-in, dictionary-out interface, so we could evaluate and replace each one independently. Models are loaded lazily, which keeps memory within our laptop's ${env.ram_gb} GB.`);

  // =============================================================== 5 Data (Suraj)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction (Suraj)" });
  s.addText("Data: 127k news articles, cleaned and leak-free", { placeholder: "title" });
  presenter(s, "Suraj Sirikonda");
  const d = R.data;
  statCard(s, 0.5, 1.3, 2.05, 1.25, fmt(d.total_articles), "AG News articles (cleaned)", HEX.accent1);
  statCard(s, 2.75, 1.3, 2.05, 1.25, fmt(d.total_sentences), "sentences", HEX.accent1);
  statCard(s, 0.5, 2.75, 2.05, 1.25, fmt(d.total_tokens), "word tokens", HEX.accent1);
  statCard(s, 2.75, 2.75, 2.05, 1.25, "4", "balanced topics", HEX.accent1);
  s.addText("Plus CoNLL-2003 (NER), CNN/DailyMail 3.0.0 (summaries) and SQuAD v1.1 (QA) to evaluate the pre-trained models", { x: 0.5, y: 4.2, w: 4.3, h: 0.7, fontSize: 12, italic: true, color: "4B5563", margin: 0, isTextBox: true });
  const steps = [
    ["Repair HTML entities", "“#39;” → apostrophe, “&amp;” → &"],
    ["Strip tags, URLs, back-slashes", "noise the tokenizer would split"],
    ["Normalize quotes and spaces", "same word, same tokens"],
    [`Remove ${d.duplicates_removed} duplicates + ${d.train_test_leakage_removed} leaked`, "test score = true generalization"],
    ["Stratified split", `${fmt(d.train)} train · ${fmt(d.val)} val · ${fmt(d.test)} test`],
  ];
  steps.forEach((st, i) => {
    const y = 1.3 + i * 0.73;
    s.addShape(pres.shapes.OVAL, { x: 5.2, y: y + 0.05, w: 0.42, h: 0.42, fill: { color: HEX.accent6 }, line: { type: "none" }, objectName: "Step number" });
    s.addText(String(i + 1), { x: 5.2, y: y + 0.05, w: 0.42, h: 0.42, align: "center", valign: "middle", fontSize: 13, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText([{ text: st[0], options: { bold: true, color: HEX.dk2, breakLine: true } }, { text: st[1], options: { color: "6B7280", fontSize: 12 } }],
      { x: 5.8, y, w: 3.7, h: 0.66, fontSize: 14, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes(`SURAJ: Our main dataset is AG News: after cleaning, ${d.total_articles.toLocaleString()} articles, ${d.total_sentences.toLocaleString()} sentences and ${d.total_tokens.toLocaleString()} word tokens, across four balanced topics. Because it comes from RSS feeds it contains broken HTML entities, so we repaired those, stripped markup, normalized whitespace, removed ${d.duplicates_removed} duplicates and ${d.train_test_leakage_removed} training articles that also appeared in the test set. We kept the official test set untouched. I will now hand over to Badrinath for the classification models.`);

  // =============================================================== 6 Models compared (Badrinath)
  pres.addSection({ title: "Topic classification (Badrinath)" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Topic classification (Badrinath)" });
  s.addText(`Two classifiers, same ${fmt(cfg.subset)} training articles`, { placeholder: "title" });
  presenter(s, "Badrinath Nooka");
  const models = [
    ["TF-IDF + Logistic Regression", `Trained by us on ${fmt(cfg.subset)} articles`, ["Bag of uni- and bi-grams", "Sparse, interpretable, very fast", "No word order or context", `${fmt(tB.parameters)} weights`], HEX.accent3, HEX.lt2],
    ["DistilBERT", `Fine-tuned by us: ${cfg.bert_epochs_trained} epoch, same ${fmt(cfg.subset)} articles`, [`Pre-trained ${arch.layers}-layer Transformer`, "Context-aware self-attention", "All weights updated (full fine-tuning)", `${fmt(dB.parameters)} parameters`], HEX.accent6, "FEF3C7"],
  ];
  models.forEach((m, i) => {
    const x = 0.5 + i * 4.6;
    card(s, x, 1.3, 4.4, 3.6, m[4]);
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.5, w: 0.5, h: 0.5, fill: { color: m[3] }, line: { type: "none" }, objectName: "Model marker" });
    s.addText(m[0], { x: x + 0.3, y: 2.1, w: 3.8, h: 0.45, fontSize: 20, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
    s.addText(m[1], { x: x + 0.3, y: 2.55, w: 3.8, h: 0.4, fontSize: 13, italic: true, color: "4B5563", margin: 0, isTextBox: true });
    s.addText(m[2].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < m[2].length - 1 } })), { x: x + 0.25, y: 3.05, w: 3.9, h: 1.7, fontSize: 14, color: "374151", margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
  });
  s.addNotes(`BADRINATH: To answer our first research question we trained two classifiers on exactly the same ${fmt(cfg.subset)} AG News articles. The first is TF-IDF with logistic regression, which we trained from scratch: a strong, fast bag-of-words baseline. The second is DistilBERT, a pre-trained ${arch.layers}-layer transformer that we fine-tuned end to end for ${cfg.bert_epochs_trained} epoch. These two are the only models in the project that we trained ourselves.`);

  // =============================================================== 7 Fine-tuning (Badrinath)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Topic classification (Badrinath)" });
  s.addText("Fine-tuning DistilBERT on a laptop CPU", { placeholder: "title" });
  presenter(s, "Badrinath Nooka");
  const hp = [["Optimizer", `AdamW, lr ${cfg.bert_lr}, wd ${cfg.weight_decay}`], ["Schedule", `${cfg.warmup_steps}-step warm-up, linear decay`], ["Batch size", `${cfg.bert_batch}`], ["Epochs", `${cfg.bert_epochs_trained} trained (${cfg.bert_steps} steps) of ${cfg.bert_epochs_planned} planned`], ["Max length", `${cfg.max_len} WordPiece tokens`], ["Device", `CPU (MPS crashes on macOS ${env.macos})`]];
  s.addTable(hp.map((r) => [{ text: r[0], options: { bold: true, color: HEX.dk2 } }, { text: r[1], options: { color: "374151" } }]),
    { x: 0.5, y: 1.3, w: 4.5, colW: [1.35, 3.15], fontSize: 13, rowH: 0.42, border: { type: "solid", pt: 0.75, color: "E5E7EB" }, fill: { color: "FFFFFF" } });
  card(s, 0.5, 4.0, 4.5, 0.95, "FEF3C7");
  s.addText([{ text: "Length-bucketed batches ", options: { bold: true, color: HEX.accent6 } }, { text: "group similar-length articles so less time is spent on padding." }],
    { x: 0.65, y: 4.05, w: 4.2, h: 0.85, fontSize: 13, color: "374151", margin: 0, valign: "middle", isTextBox: true });
  s.addImage({ path: path.join(FIG, "distilbert_loss.png"), x: 5.3, y: 1.3, w: 4.2, h: 4.2 * (R.figsize.distilbert_loss[1] / R.figsize.distilbert_loss[0]), altText: "DistilBERT training loss curve" });
  s.addText(`Loss ${cfg.loss_first.loss} → ${cfg.loss_last.loss} during epoch ${cfg.bert_epochs_trained}; validation accuracy after epoch ${cfg.bert_epochs_trained}: ${pc(cfg.bert_val[0], 2)}%`,
    { x: 5.3, y: 4.05, w: 4.2, h: 0.85, fontSize: 12, color: "4B5563", margin: 0, valign: "top", isTextBox: true });
  s.addNotes(`BADRINATH: We fine-tuned all ${fmt(dB.parameters)} parameters with AdamW, a learning rate of ${cfg.bert_lr} with warm-up and linear decay, and batch size ${cfg.bert_batch}. Apple's GPU backend crashed on our macOS version, so we trained on the CPU, and we wrote a length-bucketed sampler to reduce padding. Because of time, we completed ${cfg.bert_epochs_trained} of the ${cfg.bert_epochs_planned} planned epochs, ${cfg.bert_steps} steps, and we evaluate that epoch-${cfg.bert_epochs_trained} checkpoint. The loss fell from ${cfg.loss_first.loss} to ${cfg.loss_last.loss}, and validation accuracy after the epoch was ${pc(cfg.bert_val[0], 2)} percent.`);

  // =============================================================== 8 Results chart (Badrinath)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Topic classification (Badrinath)" });
  s.addText(`DistilBERT (1 epoch) wins: ${pc(dB.accuracy, 2)}% accuracy`, { placeholder: "title" });
  presenter(s, "Badrinath Nooka");
  const mLabels = ["Accuracy", "Precision", "Recall", "Macro-F1"], mKeys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"];
  s.addImage({ path: path.join(FIG, "cls_comparison.png"), x: 0.5, y: 1.3, w: 5.9, h: Math.min(3.7, 5.9 * (R.figsize.cls_comparison[1] / R.figsize.cls_comparison[0])), altText: "cls_comparison chart" });
  statCard(s, 6.6, 1.3, 2.9, 1.15, `+${pts(dB.accuracy, tB.accuracy)} pts`, "accuracy over TF-IDF + LR, same training data", HEX.accent6);
  statCard(s, 6.6, 2.6, 2.9, 1.15, `${pc(dB.f1_macro, 2)}%`, `macro-F1 (TF-IDF + LR: ${pc(tB.f1_macro, 2)}%)`, HEX.accent6);
  statCard(s, 6.6, 3.9, 2.9, 1.1, `${dB.inference_ms_per_article} ms`, `per article on CPU (TF-IDF: ${tB.inference_ms_per_article} ms)`, "6B7280");
  s.addNotes(`BADRINATH: Here are the results on the untouched ${fmt(R.data.test)}-article AG News test set. After just ${cfg.bert_epochs_trained} epoch, DistilBERT reached ${pc(dB.accuracy, 2)} percent accuracy, ${pc(dB.precision_macro, 2)} percent precision, ${pc(dB.recall_macro, 2)} percent recall and ${pc(dB.f1_macro, 2)} percent macro-F1. TF-IDF with logistic regression, trained on the same ${fmt(cfg.subset)} articles, reached ${pc(tB.accuracy, 2)} percent accuracy. So fine-tuning gains ${pts(dB.accuracy, tB.accuracy)} points, and the biggest gain is in precision. The cost is speed: ${dB.inference_ms_per_article} milliseconds per article on the CPU, which is still fine for an interactive tool.`);

  // =============================================================== 9 Confusion / errors (Badrinath)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Topic classification (Badrinath)" });
  s.addText("Where the model still gets confused", { placeholder: "title" });
  presenter(s, "Badrinath Nooka");
  const cmAR = R.figsize.cls_confusion_distilbert[0] / R.figsize.cls_confusion_distilbert[1];
  s.addImage({ path: path.join(FIG, "cls_confusion_distilbert.png"), x: 0.5, y: 1.2, w: 3.8 * cmAR, h: 3.8, altText: "Confusion matrix" });
  const f1c = dB.f1_per_class, cm = dB.confusion_matrix;
  const busTech = cm[2][3] + cm[3][2];
  const totalErr = cm.flat().reduce((a, b) => a + b, 0) - cm.reduce((a, r, i) => a + r[i], 0);
  s.addText([
    { text: "Sports is almost solved", options: { bold: true, color: HEX.dk2, breakLine: true } },
    { text: `F1 = ${pc(f1c.Sports, 2)}%: distinctive vocabulary (teams, scores).`, options: { color: "4B5563", breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Business ↔ Sci/Tech is the hard pair", options: { bold: true, color: HEX.dk2, breakLine: true } },
    { text: `${busTech} of ${totalErr} errors; F1 = ${pc(f1c.Business, 2)}% and ${pc(f1c["Sci/Tech"], 2)}%.`, options: { color: "4B5563", breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Many “errors” are label overlap", options: { bold: true, color: HEX.dk2, breakLine: true } },
    { text: "Tech-company earnings or telecom deals fit both topics, so the app shows all four probabilities.", options: { color: "4B5563" } },
  ], { x: 5.3, y: 1.3, w: 4.2, h: 3.7, fontSize: 14, margin: 0, valign: "top", isTextBox: true });
  s.addNotes(`BADRINATH: The confusion matrix shows where the remaining errors are. Sports is almost perfect, with F1 of ${pc(f1c.Sports, 2)} percent. The hardest pair is Business versus Sci/Tech: ${busTech} of the ${totalErr} errors are between those two topics. Stories about technology companies' finances or telecom deals genuinely belong to both, so part of the remaining error is label overlap. That is why our app shows the full probability for every topic. Now Madhu will present the pre-trained components.`);

  // =============================================================== 10 Trained vs pre-trained (Madhu)
  pres.addSection({ title: "Pre-trained components: NER and summarization (Madhu)" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Pre-trained components: NER and summarization (Madhu)" });
  s.addText("What we trained vs. what we used as-is", { placeholder: "title" });
  presenter(s, "Madhu Karishma");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } });
  const ours = { color: HEX.accent6, bold: true };
  const rowsT = [
    [hdr("Task"), hdr("Model"), hdr("Origin"), hdr("Evaluation dataset")],
    ["Topic", "DistilBERT", { text: `Fine-tuned by us (${cfg.bert_epochs_trained} epoch)`, options: ours }, `AG News test (${fmt(R.data.test)})`],
    ["Topic", "TF-IDF + LR", { text: `Trained by us (${fmt(cfg.subset)} articles)`, options: ours }, `AG News test (${fmt(R.data.test)})`],
    ["Entities", "BERT-base-NER, DistilBERT-NER", "Pre-trained, used as-is", `CoNLL-2003 test (${fmt(nerB.sentences)} sent.)`],
    ["Summary", "DistilBART-CNN, T5-small", "Pre-trained, used as-is", `CNN/DailyMail test (${R.summarization[0].n_articles})`],
    ["Summary", "Lead-3, TextRank", "Algorithms, no training", `CNN/DailyMail test (${R.summarization[0].n_articles})`],
    ["Q&A", "TinyRoBERTa, DistilBERT-SQuAD", "Pre-trained, used as-is", `SQuAD v1.1 val (${fmt(R.qa[0].n_questions)})`],
    ["Related", "MiniLM, TF-IDF", "Pre-trained as-is / fitted by us", `AG News test (${fmt(cfg.pipeline.index_size)})`],
  ].map((r) => r.map((c) => (typeof c === "string" ? { text: c, options: { color: "374151" } } : c)));
  s.addTable(rowsT, { x: 0.5, y: 1.25, w: 9.0, colW: [1.1, 2.9, 2.5, 2.5], fontSize: 12, rowH: 0.43, border: { type: "solid", pt: 0.75, color: "E5E7EB" }, fill: { color: "FFFFFF" } });
  s.addNotes(`MADHU: To be precise about our contribution: only the two topic classifiers were trained by us. DistilBERT was fine-tuned for ${cfg.bert_epochs_trained} epoch and TF-IDF plus logistic regression was trained on ${fmt(cfg.subset)} articles. Everything else, the NER models, the summarizers, the QA readers and the MiniLM encoder, are public pre-trained models that we used as-is, and we evaluated each on a public benchmark: CoNLL-2003 for entities, CNN/DailyMail for summaries, SQuAD version 1.1 for question answering, and the AG News test set for retrieval.`);

  // =============================================================== 11 NER (Madhu)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Pre-trained components: NER and summarization (Madhu)" });
  const speed = (nerB.ms_per_sentence / nerD.ms_per_sentence).toFixed(1);
  s.addText("Entities: accuracy vs. speed", { placeholder: "title" });
  presenter(s, "Madhu Karishma");
  const types = ["PER", "ORG", "LOC", "MISC", "Overall"];
  const nv = (r) => [...["PER", "ORG", "LOC", "MISC"].map((t) => +(r.per_type_f1[t] * 100).toFixed(2)), +(r.f1 * 100).toFixed(2)];
  s.addImage({ path: path.join(FIG, "ner_f1.png"), x: 0.5, y: 1.3, w: 5.9, h: Math.min(3.7, 5.9 * (R.figsize.ner_f1[1] / R.figsize.ner_f1[0])), altText: "ner_f1 chart" });
  statCard(s, 6.6, 1.3, 2.9, 1.15, `${pc(nerB.f1, 2)}%`, "F1, BERT-base-NER (used in NewsLens)", HEX.accent1);
  statCard(s, 6.6, 2.6, 2.9, 1.15, `${nerD.ms_per_sentence} ms`, `per sentence, DistilBERT-NER (vs ${nerB.ms_per_sentence} ms)`, HEX.accent4);
  s.addText("Both pre-trained, used as-is. MISC (nationalities, events) is hardest.", { x: 6.6, y: 3.95, w: 2.9, h: 1.0, fontSize: 13, color: "4B5563", margin: 0, valign: "top", isTextBox: true });
  s.addNotes(`MADHU: For named entity recognition we compared two pre-trained token classifiers, used as-is, on ${fmt(nerB.sentences)} sentences of the CoNLL-2003 test set, scored at the entity level with seqeval. BERT-base achieved ${pc(nerB.f1, 2)} percent F1 and DistilBERT ${pc(nerD.f1, 2)} percent, while DistilBERT is ${speed} times faster. People and locations are easy; the miscellaneous class is hardest. We chose BERT-base for NewsLens because a wrong entity is costly, and it still needs only ${nerB.ms_per_sentence} milliseconds per sentence.`);

  // =============================================================== 12 Summarization (Madhu)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Pre-trained components: NER and summarization (Madhu)" });
  const sumBest = R.summarization.reduce((a, b) => (b.rouge1 > a.rouge1 ? b : a));
  s.addText("Summaries: pre-trained models vs. Lead-3", { placeholder: "title" });
  presenter(s, "Madhu Karishma");
  const sysNames = R.summarization.map((r) => r.model);
  s.addImage({ path: path.join(FIG, "summarization_rouge.png"), x: 0.5, y: 1.3, w: 5.9, h: Math.min(3.7, 5.9 * (R.figsize.summarization_rouge[1] / R.figsize.summarization_rouge[0])), altText: "summarization_rouge chart" });
  statCard(s, 6.6, 1.3, 2.9, 1.15, `${sumBest.rouge1.toFixed(2)}`, `best ROUGE-1: ${sumBest.model}`, HEX.accent1);
  s.addText(R.sum_takeaway, { x: 6.6, y: 2.65, w: 2.9, h: 2.3, fontSize: 13, color: "374151", margin: 0, valign: "top", isTextBox: true });
  s.addNotes("MADHU: " + R.sum_notes + " Now Preetham will present question answering, retrieval and the demo.");

  // =============================================================== 13 QA + retrieval (Preetham)
  pres.addSection({ title: "QA, retrieval, demo and conclusion (Preetham)" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "QA, retrieval, demo and conclusion (Preetham)" });
  s.addText("Answers and related stories", { placeholder: "title" });
  presenter(s, "Preetham");
  const q1 = qa["DistilBERT-SQuAD"], q2 = qa["TinyRoBERTa-SQuAD2"];
  s.addImage({ path: path.join(FIG, "qa_retrieval.png"), x: 0.5, y: 1.25, w: 9.0, h: 9.0 * (R.figsize.qa_retrieval[1] / R.figsize.qa_retrieval[0]), altText: "QA and retrieval results chart" });
  
  s.addNotes(`PREETHAM: For question answering we compared two pre-trained extractive readers, used as-is, on ${fmt(q1.n_questions)} SQuAD version 1.1 validation questions. TinyRoBERTa reached ${q2.exact_match} exact match and ${q2.f1} F1, versus ${q1.exact_match} and ${q1.f1} for DistilBERT, at the same speed, so we use TinyRoBERTa. Its answer is always copied from the article, so it cannot invent facts. Transformers version ${env.transformers.split(".")[0]} removed the QA pipeline, so we wrote the span-extraction code ourselves. For related stories on the ${fmt(cfg.pipeline.index_size)}-article AG News test set, the pre-trained MiniLM embeddings beat TF-IDF on every metric: precision at 5 rose from ${pc(ret[0]["P@5"], 2)} to ${pc(ret[1]["P@5"], 2)} percent.`);

  // =============================================================== 14 Demo (Preetham)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "QA, retrieval, demo and conclusion (Preetham)" });
  s.addText("Live demo: one article in, one brief out", { placeholder: "title" });
  presenter(s, "Preetham");
  const demo = R.demo;
  card(s, 0.5, 1.25, 4.2, 3.75, HEX.lt2);
  s.addText("INPUT ARTICLE", { x: 0.7, y: 1.4, w: 3.8, h: 0.3, fontSize: 11, bold: true, color: HEX.accent1, margin: 0, isTextBox: true });
  s.addText(demo.article.slice(0, demo.article.indexOf("Agency officials")).trim() + " …", { x: 0.7, y: 1.75, w: 3.8, h: 2.55, fontSize: 11, color: "374151", margin: 0, valign: "top", isTextBox: true });
  s.addText([{ text: "Q: ", options: { bold: true } }, { text: demo.question }], { x: 0.7, y: 4.45, w: 3.8, h: 0.4, fontSize: 12, color: HEX.dk2, margin: 0, isTextBox: true });
  const top = Object.entries(demo.brief.topic_scores)[0];
  const out = [
    ["Topic", `${top[0]}  (${pc(top[1], 2)}%)`],
    ["Entities", Object.entries(demo.brief.entities).map(([k, v]) => `${k}: ${v.slice(0, 3).join(", ")}`).join("\n")],
    ["Summary", demo.brief.summary.replace(/ \./g, ".")],
    ["Answer", `${demo.brief.qa.answer}  (confidence ${demo.brief.qa.confidence})`],
  ];
  let y = 1.25;
  const hs = [0.4, 1.0, 1.65, 0.4];
  out.forEach((o, i) => {
    s.addText(o[0].toUpperCase(), { x: 5.0, y, w: 1.0, h: 0.3, fontSize: 11, bold: true, color: HEX.accent6, margin: 0, isTextBox: true });
    s.addText(o[1], { x: 6.0, y, w: 3.5, h: hs[i], fontSize: 11, color: "1F2A37", margin: 0, valign: "top", isTextBox: true });
    y += hs[i] + 0.08;
  });
  s.addText("Run it: python app.py, then open the local Gradio link", { x: 5.0, y: 4.75, w: 4.5, h: 0.3, fontSize: 11, italic: true, color: "6B7280", margin: 0, isTextBox: true });
  s.addNotes("PREETHAM: Now the live demo. [Switch to the browser running python app.py.] I paste a news article and ask a question. NewsLens returns the topic with probabilities from our fine-tuned DistilBERT, the organizations and places from the NER model, a short summary, the most similar stories from our index, and the answer span. This slide shows the actual output for the same article, as a backup in case the live demo has problems.");

  // =============================================================== 15 Discussion (Preetham)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "QA, retrieval, demo and conclusion (Preetham)" });
  s.addText("Challenges, limitations and fixes", { placeholder: "title" });
  presenter(s, "Preetham");
  const disc = [
    ["FaMicrochip", "Apple GPU (MPS) crashed on macOS", "CPU training and evaluation, length-bucketed batches"],
    ["FaWrench", `QA pipeline removed in Transformers ${env.transformers.split(".")[0]}`, "wrote our own span-extraction reader"],
    ["FaClock", `Limited training: ${cfg.bert_epochs_trained} epoch, ${fmt(cfg.subset)} articles`, "results are conservative; full training is future work"],
    ["FaBalanceScale", "Business vs Sci/Tech overlap", "show full probability scores, not just the top label"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.5 + (i % 2) * 4.6, yy = 1.3 + Math.floor(i / 2) * 1.85;
    card(s, x, yy, 4.4, 1.65);
    await iconCircle(s, x + 0.2, yy + 0.25, 0.6, disc[i][0], i === 2 ? HEX.accent5 : HEX.accent6);
    s.addText(disc[i][1], { x: x + 1.0, y: yy + 0.2, w: 3.25, h: 0.65, fontSize: 15, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
    s.addText(disc[i][2], { x: x + 1.0, y: yy + 0.88, w: 3.25, h: 0.65, fontSize: 13, color: "4B5563", margin: 0, valign: "top", isTextBox: true });
  }
  s.addNotes(`PREETHAM: We faced real engineering challenges. The Apple GPU backend crashed on our macOS version, both for training and for evaluation, so everything ran on the CPU. The Transformers library removed its QA pipeline, so we wrote our own reader. Our training budget was limited: DistilBERT was fine-tuned for ${cfg.bert_epochs_trained} epoch on ${fmt(cfg.subset)} articles, so our classification numbers are conservative. And Business and Sci/Tech genuinely overlap, so the app shows all topic probabilities.`);

  // =============================================================== 16 Conclusion (Preetham)
  s = pres.addSlide({ masterName: "CONTENT_DARK", sectionTitle: "QA, retrieval, demo and conclusion (Preetham)" });
  s.addText("Conclusion and future work", { placeholder: "title" });
  presenter(s, "Preetham", true);
  const concl = [
    [`${pc(dB.accuracy, 2)}%`, `topic accuracy, DistilBERT fine-tuned ${cfg.bert_epochs_trained} epoch (TF-IDF + LR: ${pc(tB.accuracy, 2)}%)`],
    [`${pc(nerB.f1, 2)}`, "entity F1, BERT-base-NER on CoNLL-2003"],
    [`${q2.f1.toFixed(2)}`, "QA F1, TinyRoBERTa on SQuAD v1.1"],
    [`${pc(ret[1]["P@5"], 2)}%`, `P@5, MiniLM on AG News (TF-IDF: ${pc(ret[0]["P@5"], 2)}%)`],
  ];
  concl.forEach((c, i) => {
    const x = 0.5 + i * 2.3;
    s.addText(c[0], { x, y: 1.3, w: 2.1, h: 0.75, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: HEX.accent2, margin: 0, isTextBox: true });
    s.addText(c[1], { x, y: 2.1, w: 2.1, h: 1.2, fontSize: 13, color: "E5E7EB", margin: 0, valign: "top", isTextBox: true });
  });
  s.addText([{ text: "Future work: ", options: { bold: true, color: HEX.accent2 } }, { text: "train and evaluate a BiLSTM baseline on the same data; complete the full DistilBERT schedule on all training data; fine-tune NER and summarization on recent news; add factual-consistency checks; support multiple languages." }],
    { x: 0.5, y: 3.45, w: 9.0, h: 1.0, fontSize: 14, color: "E5E7EB", margin: 0, valign: "top", isTextBox: true });
  s.addText([{ text: "Thank you! Questions?   ·   Code: " }, { text: "https://github.com/surajreddy0011/NewsLens", options: { hyperlink: { url: "https://github.com/surajreddy0011/NewsLens" }, color: HEX.accent2 } }], { x: 0.5, y: 4.75, w: 8.3, h: 0.4, fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addNotes(`PREETHAM: To conclude: fine-tuning DistilBERT for just ${cfg.bert_epochs_trained} epoch beat a TF-IDF baseline trained on the same data, ${pc(dB.accuracy, 2)} versus ${pc(tB.accuracy, 2)} percent accuracy. The pre-trained components we evaluated give strong entity recognition, question answering and retrieval, and extractive outputs keep the brief factual. The whole system runs on a laptop CPU. For future work, we will add a BiLSTM baseline, complete the full fine-tuning schedule on all data, adapt the pre-trained models to recent news and add factual-consistency checks. Thank you, we are happy to take questions.`);

  const out_ = path.join(ROOT, "docs", "NewsLens_Presentation.pptx");
  await pres.writeFile({ fileName: out_ });
  await applyTheme(out_, THEME);
  console.log("wrote", out_);
})();
