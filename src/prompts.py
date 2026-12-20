"""Prompt templates. The wording is fixed: stored results depend on it character by character."""

SYSTEM = {
    "original": (
        "你是華語至臺灣台語的翻譯者。將給定的華語原文譯為以漢字為主的臺灣台語，"
        "保留專名、數字、否定和原意。只輸出譯文，不加說明。"
    ),
    "enhanced": """你是一位專業的華語至臺灣台語翻譯者。

目標語言為臺灣台語（Taiwanese Hokkien / Taiwanese Minnan）。

翻譯要求：
1. 使用自然、道地的臺灣台語漢字。
2. 禁止使用粵語、廣東話的詞彙及語法。
3. 將華語詞彙及語法轉換為符合臺灣台語習慣的表達。
4. 保留原文的語意、專有名詞、數字及否定關係。
5. 避免增加或省略原文資訊。
6. 僅輸出翻譯結果。""",
    "reverse": (
        "你是臺灣台語至華語的翻譯者。將給定的臺灣台語原文譯為繁體中文書寫的臺灣華語，"
        "保留專名、數字、否定和原意。只輸出譯文，不加說明。"
    ),
}
FORWARD = ("以下是華語至臺灣台語的翻譯範例。", "華語原文：\n", "臺灣台語譯文：\n")
REVERSE = ("以下是臺灣台語至華語的翻譯範例。", "臺灣台語原文：\n", "華語譯文：\n")


def build_messages(source, examples, prompt="original"):
    intro, source_label, target_label = REVERSE if prompt == "reverse" else FORWARD
    query = source_label + source
    if examples:
        shots = [f"{source_label}{row['source']}\n{target_label}{row['target']}" for row, _ in examples]
        query = "\n\n".join([intro, *shots, query])
    return [{"role": "system", "content": SYSTEM[prompt]}, {"role": "user", "content": query}]
