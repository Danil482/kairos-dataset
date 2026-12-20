"""Generate the report from completed experiment results."""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"/"lab1"
LABELS = {
    "baseline":"Original HGB",
    "hgb_history_300":"HGB + features, ≤300",
    "hgb_history_600":"HGB + features, ≤600",
    "catboost_history_d6":"CatBoost + features, depth 6",
    "catboost_history_d8":"CatBoost + features, depth 8",
    "tfidf_C03":"TF-IDF + LR, C=0.3",
    "tfidf_C1":"TF-IDF + LR, C=1",
    "tfidf_metadata":"TF-IDF + features + LR",
    "minilm_logistic":"MiniLM + LR",
    "minilm_history_catboost":"MiniLM + features + CatBoost",
}


def read(name):
    return json.loads((OUT/name).read_text())


def hyperlink(paragraph, text, url):
    rel = paragraph.part.relate_to(url,RT.HYPERLINK,is_external=True)
    link = OxmlElement("w:hyperlink"); link.set(qn("r:id"),rel)
    run = OxmlElement("w:r"); prop = OxmlElement("w:rPr")
    color = OxmlElement("w:color");color.set(qn("w:val"),"205A86");prop.append(color)
    run.append(prop); t = OxmlElement("w:t");t.text=text;run.append(t)
    link.append(run);paragraph._p.append(link)


def table(doc, headers, rows, widths, bold_rows=(), numeric_columns=None):
    numeric_columns = set(range(1,len(headers))) if numeric_columns is None else numeric_columns
    t = doc.add_table(rows=1,cols=len(headers))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,width in zip(t.columns,widths): col.width=Inches(width)
    for cell,width,title in zip(t.rows[0].cells,widths,headers):
        cell.width=Inches(width);cell.text=title
    for values in rows:
        cells=t.add_row().cells
        for cell,width,value in zip(cells,widths,values):
            cell.width=Inches(width);cell.text=str(value)
    for i,row in enumerate(t.rows):
        no_split=OxmlElement("w:cantSplit");row._tr.get_or_add_trPr().append(no_split)
        for j,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc=cell._tc.get_or_add_tcPr()
            borders=OxmlElement("w:tcBorders")
            for edge in ("top","left","bottom","right"):
                b=OxmlElement("w:"+edge);b.set(qn("w:val"),"single")
                b.set(qn("w:sz"),"4");b.set(qn("w:color"),"D9D9D9");borders.append(b)
            tc.append(borders)
            if i==0:
                shade=OxmlElement("w:shd");shade.set(qn("w:fill"),"E6ECF1");tc.append(shade)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
                p.paragraph_format.line_spacing=1.0
                if j in numeric_columns:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                for r in p.runs:
                    r.font.name="Times New Roman";r.font.size=Pt(11)
                    r.bold=i==0 or i-1 in bold_rows
    repeat=OxmlElement("w:tblHeader");t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for cell in t.rows[0].cells:
        for p in cell.paragraphs:p.paragraph_format.keep_with_next=True
    return t


def paragraph(doc,text,small=False):
    p=doc.add_paragraph(text)
    if small:
        for run in p.runs:run.font.size=Pt(10.5)
    return p


def main():
    final=read("final_test.json")
    validation=read("validation_results.json")
    selected=read("selection.json")
    candidates=read("all_validation_candidates.json")
    assert len(validation["models"])==10 and len(candidates)==20
    baseline=final["baseline_same_test"]; metric=final["metrics"]
    winner=selected["name"]
    doc=Document(); section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
    for name in ("Normal","Title","Subtitle","Heading 1","Heading 2","Header","Footer"):
        style=doc.styles[name];style.font.name="Times New Roman";style.font.color.rgb=RGBColor(0,0,0)
        fonts=style.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ("asciiTheme","hAnsiTheme","eastAsiaTheme","cstheme"):
            fonts.attrib.pop(qn("w:"+attr),None)
        for attr in ("ascii","hAnsi","eastAsia","cs"):fonts.set(qn("w:"+attr),"Times New Roman")
    normal=doc.styles["Normal"];normal.font.size=Pt(12)
    normal.paragraph_format.line_spacing=1.1;normal.paragraph_format.space_after=Pt(6)
    doc.styles["Title"].font.size=Pt(18)
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"),"nil")
    heading=doc.styles["Heading 1"];heading.font.size=Pt(15);heading.font.bold=True
    heading.paragraph_format.space_before=Pt(12);heading.paragraph_format.space_after=Pt(6)
    heading.paragraph_format.keep_with_next=True
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)
    doc.core_properties.title="Lab 1. Predicting LinkedIn Post Success"
    doc.core_properties.author="Redkin Danil"

    doc.add_paragraph("Lab 1. Predicting LinkedIn Post Success",style="Title")
    paragraph(doc,"ITMO Social Media Analytics, Agents, and LLMs in Marketing and Business",small=True)
    paragraph(doc,"Author: Redkin Danil; experiments completed on 20 December 2026",small=True)
    paragraph(doc,f"The selected ensemble achieved Macro-F1 {metric['macro_f1']:.4f} on the official "
        f"409-post test set, compared with {baseline['macro_f1']:.4f} for the original baseline on the "
        "same posts. Model selection used validation only; the final model was fixed before test evaluation.")
    doc.add_heading("Task and data",level=1)
    paragraph(doc,"Predict whether a post performs below (0), typically (1), or above (2) its author's "
        "usual level. The release contains 89,018 labelled posts. The reference level is the median "
        "log(1 + reactions) over at least five earlier own posts. Released class thresholds remain fixed. "
        "Macro-F1 is primary because all three classes should matter despite their unequal frequencies; "
        "QWK additionally measures the severity of errors between ordered classes.")
    paragraph(doc,"Source: dataset release README (17 December 2026), sections Labels and The split.",small=True)
    doc.add_heading("Evaluation protocol",level=1)
    table(doc,["Partition","Posts","Authors","Purpose"],[
        ["Train + context","70,566","3,301","Training"],
        ["Validation","409","409","Model selection"],
        ["Test","409","409","Final evaluation"]],[2.0,1.0,1.0,2.5],numeric_columns={1,2})
    paragraph(doc,"The official split_811.json separates authors. Validation and test each score one "
        "target per author: the latest labelled own post that was at least 30 days old when crawled. "
        "Earlier posts of held-out authors provide history, but do not train the classifier.")
    paragraph(doc,"The published Macro-F1 0.5410, QWK 0.4576 and accuracy 0.5465 were reproduced on "
        "the legacy 17,623-post test set (repository README, Baseline). Those scores concern a different "
        "split; the direct comparison below uses the same 409 official targets.",small=True)
    doc.add_heading("Leakage controls",level=1)
    paragraph(doc,"Current-post engagement counts, labels, author IDs and post IDs are excluded from "
        "predictors. New history features use strictly earlier timestamps. TF-IDF, imputation and scaling "
        "are fitted on training data only. Four temporal invariance checks passed.")
    paragraph(doc,"The advanced pipeline parses mixed-format crawl dates and replaces the original "
        "release-wide median imputation of post age. The original baseline was reproduced without changes.",small=True)

    doc.add_page_break()
    doc.add_heading("Validation experiments",level=1)
    paragraph(doc,"Ten individual models and ten ensembles were ranked by validation Macro-F1. "
        "Ensembles averaged the top three models: nine weighted pairs (0.25/0.50/0.75) "
        "and one equal-weight triple.")
    rows=[];names=[]
    for name,record in validation["models"].items():
        names.append(name)
        rows.append([LABELS[name],f"{record['macro_f1']:.4f}",f"{record['qwk']:.4f}",f"{record['accuracy']:.4f}"])
    ensemble_name=max((n for n in candidates if n.startswith("ensemble")),key=lambda n:candidates[n]["macro_f1_full_precision"])
    rec=candidates[ensemble_name];names.append(ensemble_name)
    rows.append(["Best ensemble",f"{rec['macro_f1']:.4f}",f"{rec['qwk']:.4f}",f"{rec['accuracy']:.4f}"])
    table(doc,["Approach","Macro-F1","QWK","Accuracy"],rows,[3.25,1.15,1.0,1.1],
          bold_rows=[i for i,n in enumerate(names) if n==winner])
    doc.add_heading("Why these approaches were tried",level=1)
    paragraph(doc,"Engineered features test recent author trends beyond the baseline's long-term level. "
        "The 59 numeric predictors plus content type cover reaction dynamics, spread, posting gaps, "
        "length changes and attachments. HGB tested 300/600 iteration caps with early stopping; "
        "CatBoost used depths 6/8 and 800 iterations, with balanced classes.")
    paragraph(doc,"TF-IDF tests cheap lexical signals: up to 40,000 word 1–2-grams and 20,000 "
        "character 3–5-grams. Logistic regression (LR) used C=0.3/1, with a numeric-feature variant. "
        "Frozen MiniLM tests semantics beyond exact keywords without fine-tuning.")
    p=paragraph(doc,"The local ")
    hyperlink(p,"all-MiniLM-L6-v2","https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2")
    p.add_run(" encoder supplied 384-dimensional L2-normalised vectors (first 128 tokens) "
        "for LR and CatBoost.")
    doc.add_heading("Selection decision",level=1)
    paragraph(doc,f"Validation favoured equal averaging of CatBoost depth 8 on engineered features "
        f"and depth 6 with MiniLM: Macro-F1 {selected['macro_f1']:.4f} versus 0.6451 for the best "
        "individual model. This tested whether their predictions complement each other. Weights "
        "0.5/0.5 were frozen in selection.json before test.")

    doc.add_page_break()
    doc.add_heading("Final test evaluation",level=1)
    table(doc,["Model","Macro-F1","QWK","Accuracy"],[
        ["Original baseline",f"{baseline['macro_f1']:.4f}",f"{baseline['qwk']:.4f}",f"{baseline['accuracy']:.4f}"],
        ["Selected ensemble",f"{metric['macro_f1']:.4f}",f"{metric['qwk']:.4f}",f"{metric['accuracy']:.4f}"]],
        [3.25,1.15,1.0,1.1],bold_rows=[1])
    lo,hi=final["macro_f1_delta_author_bootstrap_95_ci"]
    paragraph(doc,f"Macro-F1 improvement: {final['macro_f1_delta']:+.4f}. Paired author bootstrap "
        f"(2,000 resamples, seed 42) gives a 95% interval of [{lo:+.4f}, {hi:+.4f}] for the improvement.")
    doc.add_heading("Confusion matrix",level=1)
    paragraph(doc,"Rows are true classes; columns are predicted classes.",small=True)
    table(doc,["Class","below","typical","above"],
        [[name,*row] for name,row in zip(["below","typical","above"],final["confusion_matrix"])],
        [3.25,1.15,1.0,1.1])
    f=final["f1_by_class"]
    paragraph(doc,f"Class F1: below {f['below']:.4f}; typical {f['typical']:.4f}; above {f['above']:.4f}.")
    doc.add_heading("Results and interpretation",level=1)
    best_name=max(validation["models"],key=lambda n:validation["models"][n]["macro_f1_full_precision"])
    best_single=validation["models"][best_name]["macro_f1"]
    text_best=max(validation["models"][n]["macro_f1"] for n in ("tfidf_C03","tfidf_C1"))
    emb_only=validation["models"]["minilm_logistic"]["macro_f1"]
    emb_cat=validation["models"]["minilm_history_catboost"]["macro_f1"]
    paragraph(doc,f"The strongest individual model was {LABELS[best_name]} "
        f"(validation Macro-F1 {best_single:.4f}). Text alone did not justify replacing the baseline: "
        f"TF-IDF reached {text_best:.4f} and MiniLM {emb_only:.4f}. Adding numeric features "
        f"to MiniLM with CatBoost reached {emb_cat:.4f}; its contribution was useful in the "
        "validation-selected ensemble. TF-IDF with numeric features reached 0.6001, but no "
        "numeric-only LR ablation was run, so this does not isolate the contribution of text.")
    doc.add_heading("Limitations",level=1)
    paragraph(doc,"The 409-author validation set makes close rankings uncertain; the lower final "
        "test score illustrates the need for held-out evaluation. MiniLM mainly targets English and "
        "long posts were truncated. Media content was not analysed: only metadata and supplied "
        "pseudonymised transcripts were used. Reaction and follower counts are crawl-time snapshots, "
        "limiting claims about prediction at publication time.")
    destination=OUT/"Lab1_Report.docx";doc.save(destination)
    print(destination)


if __name__ == "__main__":
    main()
