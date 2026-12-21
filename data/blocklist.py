"""Reject documents with adult content.

Uses the LDNOOBW word lists (CC-BY 4.0), which cover all our languages, plus a short
list of explicit terms.
"""

import re
import urllib.request

URL = (
    "https://raw.githubusercontent.com/LDNOOBW/"
    "List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/"
    "5faf2ba42d7b1c0977169ec3611df25a3c08eb13/{lang}"
)

# One match is enough.
EXPLICIT = re.compile(
    r"\b(?:porno|porn (?:video|movie|site|star|tube)|free porn|pornhub|xvideos|xhamster|xnxx|hentai"
    r"|blowjob|cumshot|creampie|gangbang|milfs?\b|camgirl|sex ?cam|live sex|sex chat|sex video"
    r"|escort girl|fickfilm|sexe gratuit|plan cul|sexo gratis|putas\b|video hard|sexfilm)"
    r"|无码|無碼|無修正|成人视频|成人影片|成人電影|色情|情色|做爱|操逼|鸡巴|约炮|口交|肛交|淫荡|淫水|援交|叫床|一夜情"
    r"|中出し|潮吹き|膣内|おまんこ|まんこ|ちんぽ|電マ|フェラチオ|手コキ|オナニー|デリヘル|エロ動画|エロ画像"
    r"|アダルト動画|AV女優|セフレ|出会い系|人妻|巨乳"
    r"|سكس|شرموط|إباحي|اباحي",
    re.IGNORECASE,
)
ADULT_URL = re.compile(
    r"porn|xxx|hentai|(?<![a-z])sexe?(?![a-z])|adult|erotic|erotik|escort|milf", re.I
)
MINORS = re.compile(
    r"\b(?:teens?|schoolgirls?|lolitas?|underage|lycéennes?|colegialas?|schulmädchen)\b"
    r"|女子校生|女子高生|女子中学生|女子小学生|ロリ|幼女|少女|萝莉|蘿莉|幼女|女学生|学生妹",
    re.IGNORECASE,
)

# Listed terms that are too common in normal text to count on their own.
COMMON = {
    "en": {"sex", "sexual", "sexually", "sexuality", "rape", "domination", "butt"},
    "fr": {"con", "jouir", "gueule"},
    "de": {"vögeln", "nackt"},
    "es": {"sexo", "asesinato", "drogas", "orina", "infierno"},
    "it": {"regina", "spagnola", "pesce", "pompa", "montare", "battere"},
    "pt": {"comer", "pinto", "aranha", "mama", "inferno", "amador"},
    "nl": {"beurt", "del", "pot", "hol", "bekken", "paal", "naakt"},
    "ar": {"فرج"},
    "ja": set(
        "女の子 支配 嫌い 奴隷 カント ファンタジー 人種 殺人事件 ディック 噴出 縛り 挿入 "
        "フック グロ "
        "なめ 裸 両性 両刀 宦官 糞 誘惑 拷問 デブ ホモ 脱衣 女装".split()
    ),
    "zh": set(
        "老母 祖宗 成人 激情 卵子 私服 野鸡 老二 "
        "白痴 白癡 交配 月经 精子 乳房 处女 靠背 九游 刚度".split()
    ),
}


class AdultFilter:
    def __init__(self, terms, lang):
        self.common = COMMON.get(lang, set())
        # short ASCII terms such as "sm" or "3p" match too much
        terms = {t.strip().lower() for t in terms}
        terms = {t for t in terms if len(t) > (2 if t.isascii() else 1)}
        parts = [
            re.escape(t) if lang in ("zh", "ja") and not t.isascii() else rf"\b{re.escape(t)}\b"
            for t in sorted(terms, key=len, reverse=True)
        ]
        self.listed = re.compile("|".join(parts) or r"(?!)")

    @classmethod
    def load(cls, lang):
        with urllib.request.urlopen(URL.format(lang=lang), timeout=30) as r:
            terms = r.read().decode("utf-8").splitlines()
        if len(terms) < 20:
            raise RuntimeError(f"unexpected word list for {lang}")
        return cls(terms, lang)

    def __call__(self, text, url=""):
        if ADULT_URL.search(url) or EXPLICIT.search(text):
            return True
        hits = set(self.listed.findall(text.lower()))
        if hits and MINORS.search(text):
            return True
        return len(hits - self.common) >= 2
