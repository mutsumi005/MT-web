import gradio as gr
import torch
import base64
from transformers import MBartForConditionalGeneration, MBart50Tokenizer

# === 模型路徑 ===
atayal_mbart_path = "./atayal_mbart/checkpoint-3420"
ch_mbart_path = "./ch_mbart/checkpoint-3420"

# === 載入模型與 tokenizer ===
atayal_tokenizer = MBart50Tokenizer.from_pretrained(atayal_mbart_path)
atayal_model = MBartForConditionalGeneration.from_pretrained(atayal_mbart_path)
atayal_tokenizer.src_lang = "en_XX"

ch_tokenizer = MBart50Tokenizer.from_pretrained(ch_mbart_path)
ch_model = MBartForConditionalGeneration.from_pretrained(ch_mbart_path)
ch_tokenizer.src_lang = "zh_CN"

device = "cuda" if torch.cuda.is_available() else "cpu"
atayal_model = atayal_model.to(device)
ch_model = ch_model.to(device)

# === Base64 圖片處理 ===
def img_to_base64_str(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# === 圖片資料 URI ===
mt_logo = f"data:image/jpeg;base64,{img_to_base64_str('MT.jpg')}"
logo = f"data:image/png;base64,{img_to_base64_str('CSIE logo.png')}"
fju_logo = f"data:image/png;base64,{img_to_base64_str('輔大資工.png')}"

# === 翻譯函數 ===
def translate(text, direction):
    if direction == "atayal_to_zh":
        if not text.strip():
            return "⚠️ 請輸入泰雅語羅馬拼音文字"
        inputs = atayal_tokenizer(text, return_tensors="pt").to(device)
        generated = atayal_model.generate(
            **inputs,
            forced_bos_token_id=atayal_tokenizer.lang_code_to_id["zh_CN"],
            max_length=128,
            num_beams=5,
        )
        return atayal_tokenizer.decode(generated[0], skip_special_tokens=True)
    else:
        if not text.strip():
            return "⚠️ 請輸入中文文字"
        inputs = ch_tokenizer(text, return_tensors="pt").to(device)
        generated = ch_model.generate(
            **inputs,
            forced_bos_token_id=ch_tokenizer.lang_code_to_id["en_XX"],
            max_length=128,
            num_beams=5,
        )
        return ch_tokenizer.decode(generated[0], skip_special_tokens=True)

# === 翻譯方向中英文選項映射 ===
direction_map = {
    "中文": ["泰雅語 → 中文", "中文 → 泰雅語"],
    "English": ["Atayal → Chinese", "Chinese → Atayal"]
}

direction_code_map = {
    "泰雅語 → 中文": "atayal_to_zh",
    "中文 → 泰雅語": "zh_to_atayal",
    "Atayal → Chinese": "atayal_to_zh",
    "Chinese → Atayal": "zh_to_atayal"
}

# === 範例說明文字 ===
example_text = (
    "Mye'a su nqu Yaba hiya nanak ga puqing na insuna, wal nya galan puqing na insuna uziy qu Laqi Mlikuy.\n"
    "正如父親本身是生命的根源，他也使兒子成為生命的根源。\n\n"
    "Yasa ru pqasun nha mnaga mtta qasu qu hiya; misuw balay tehuk squ hiyal sinngusan nha qu qasu la.\n"
    "他們這才歡欣地接他上船；船立刻到達目的地。\n\n"
    "nanu yasa kyapun nha qu lhga, ru bhlan nha bling tehuk kinsuxan, baha hmswa trang nasa ga mhngan la.\n"
    "所以拘捕他們，把他們囚禁在監獄裏到隔日，因為那時天色黑了。"
)

# === UI 文字內容 ===
def get_ui_texts(lang, direction):
    zh = {
        "title_html": f'''
            <div style="display: flex; flex-direction: column; align-items: flex-start;">
                <div style="display: flex; align-items: center;">
                    <img src="{mt_logo}" style="height:60px;margin-right:10px;">
                    <h1>泰雅語翻譯系統</h1>
                </div>
                <pre style="white-space: pre-wrap; font-size: 14px; margin-top: 10px; color: #333;">{example_text}</pre>
            </div>
        ''',
        "input_label": "輸入泰雅語羅馬拼音" if direction == "atayal_to_zh" else "輸入中文",
        "output_label": "翻譯結果（中文）" if direction == "atayal_to_zh" else "翻譯結果（泰雅語羅馬拼音）",
        "button": "開始翻譯",
        "clear_button": "清除"
    }
    en = {
        "title_html": f'''
            <div style="display: flex; flex-direction: column; align-items: flex-start;">
                <div style="display: flex; align-items: center;">
                    <img src="{mt_logo}" style="height:60px;margin-right:10px;">
                    <h1>Atayal Translation System</h1>
                </div>
                <pre style="white-space: pre-wrap; font-size: 14px; margin-top: 10px; color: #333;">{example_text}</pre>
            </div>
        ''',
        "input_label": "Enter Atayal romanized text" if direction == "atayal_to_zh" else "Enter Chinese text",
        "output_label": "Translation (Chinese)" if direction == "atayal_to_zh" else "Translation (Atayal romanization)",
        "button": "Translate",
        "clear_button": "Clear"
    }
    return zh if lang == "中文" else en

# === Footer HTML ===
def get_footer_html(lang):
    style = "text-align: left; margin-top: 40px; font-size: 16px; line-height: 1.8;"
    link_lab = "https://alienatfju.github.io/lab/"
    link_fju = "https://csie2.fju.edu.tw/"
    if lang == "中文":
        return f"""
        <div style="{style}">
            <p><strong>系統開發：李偉源 / 徐嘉連</strong></p>
            <p><strong>電子郵件：alien@csie.fju.edu.tw</strong></p>
            <a href="{link_lab}" target="_blank" style="display: flex; align-items: center; text-decoration: none; color: inherit;">
                <img src="{logo}" style="height:60px;margin-right:10px;">
                <p style="margin: 0;"><strong>知識工程實驗室 / Knowledge Engineering Lab</strong></p>
            </a>
            <p><strong>致謝</strong></p>
            <p>特別感謝錦繡台灣語言協會（Formosa Languages Association）提供寶貴的泰雅語語音資料，使本系統得以順利開發。</p>
            <div style="margin-top: 10px;">
                <a href="{link_fju}" target="_blank">
                    <img src="{fju_logo}" style="height:60px;">
                </a>
            </div>
        </div>
        """
    else:
        return f"""
        <div style="{style}">
            <p><strong>Developers: Wei-Yuan Li / Chia-Lien Hsu</strong></p>
            <p><strong>Email: alien@csie.fju.edu.tw</strong></p>
            <a href="{link_lab}" target="_blank" style="display: flex; align-items: center; text-decoration: none; color: inherit;">
                <img src="{logo}" style="height:60px;margin-right:10px;">
                <p style="margin: 0;"><strong>Knowledge Engineering Lab</strong></p>
            </a>
            <p><strong>Acknowledgement</strong></p>
            <p>Special thanks to Formosa Languages Association for providing valuable Atayal speech data that made this system possible.</p>
            <div style="margin-top: 10px;">
                <a href="{link_fju}" target="_blank">
                    <img src="{fju_logo}" style="height:60px;">
                </a>
            </div>
        </div>
        """

# === 建立 Gradio 介面 ===
with gr.Blocks() as demo:
    lang_selector = gr.Radio(["中文", "English"], value="中文", label="介面語言 / Language")
    direction_selector = gr.Radio(choices=direction_map["中文"], value=direction_map["中文"][0], label="翻譯方向 / Translation Direction")

    init_texts = get_ui_texts("中文", direction_code_map[direction_map["中文"][0]])
    title_html = gr.HTML(value=init_texts["title_html"])
    input_box = gr.Textbox(label=init_texts["input_label"])
    output_box = gr.Textbox(label=init_texts["output_label"], interactive=False)

    with gr.Row():
        translate_btn = gr.Button(init_texts["button"])
        clear_btn = gr.Button(init_texts["clear_button"])

    footer_html = gr.HTML(value=get_footer_html("中文"))

    def update_ui(lang, direction_display):
        options = direction_map[lang]
        if direction_display not in options:
            direction_display = options[0]
        direction_code = direction_code_map[direction_display]
        texts = get_ui_texts(lang, direction_code)
        footer = get_footer_html(lang)
        return (
            gr.update(value=texts["title_html"]),
            gr.update(label=texts["input_label"]),
            gr.update(label=texts["output_label"]),
            gr.update(value=texts["button"]),
            gr.update(value=direction_display, choices=options),
            gr.update(value=footer),
            gr.update(value=texts["clear_button"]),  # 按鈕文字更新
            gr.update(value=""),  # 清空輸入框
            gr.update(value=""),  # 清空輸出框
        )

    def translate_wrapper(text, direction_display):
        direction_code = direction_code_map[direction_display]
        return translate(text, direction_code)

    def clear_textbox():
        return "", ""

    lang_selector.change(
        update_ui,
        inputs=[lang_selector, direction_selector],
        outputs=[title_html, input_box, output_box, translate_btn, direction_selector, footer_html, clear_btn, input_box, output_box]
    )
    direction_selector.change(
        update_ui,
        inputs=[lang_selector, direction_selector],
        outputs=[title_html, input_box, output_box, translate_btn, direction_selector, footer_html, clear_btn, input_box, output_box]
    )
    translate_btn.click(
        fn=translate_wrapper,
        inputs=[input_box, direction_selector],
        outputs=output_box
    )
    clear_btn.click(
        fn=clear_textbox,
        outputs=[input_box, output_box]
    )

    demo.load(
        fn=update_ui,
        inputs=[lang_selector, direction_selector],
        outputs=[title_html, input_box, output_box, translate_btn, direction_selector, footer_html, clear_btn, input_box, output_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862)
