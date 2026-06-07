from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-MiniLM-L3-v2")

texts = [
    "نقل و انتقالات استقلال با بازیکن جدید",
    "لیگ برتر فوتبال ایران امروز آغاز شد",
    "ترامپ درباره ایران صحبت کرد",
    "جلسه کابینه آمریکا برگزار شد",
    "والیبال ایران در لیگ ملت‌ها پیروز شد",
    "آرسنال در لیگ قهرمانان شکست خورد",
    "پرسپولیس قهرمان جام حذفی شد",
    "انتخابات آمریکا و واکنش جهانی"
]

# ======================
# TOP LEVEL
# ======================
top_anchors = {
    "sports": "فوتبال والیبال لیگ مسابقه تیم ورزش",
    "politics": "ترامپ انتخابات دولت آمریکا سیاست کابینه"
}

sports_sub = {
    "football_league": "لیگ برتر فوتبال پرسپولیس استقلال جدول بازی",
    "football_match": "نتیجه بازی شکست برد گل مسابقه",
    "football_transfer": "نقل و انتقالات قرارداد بازیکن خرید فروش",
    "volleyball": "والیبال سرویس امتیاز لیگ ملت‌ها"
}

politics_sub = {
    "elections": "انتخابات رأی ریاست جمهوری کمپین",
    "government": "دولت کابینه جلسه وزیر تصمیم",
    "international": "آمریکا ایران سیاست خارجی تنش گفتگو"
}

top_emb = {k: model.encode(v) for k, v in top_anchors.items()}
sports_emb = {k: model.encode(v) for k, v in sports_sub.items()}
politics_emb = {k: model.encode(v) for k, v in politics_sub.items()}

# ======================
# RULE ENGINE (بهبود مهم)
# ======================
def rule_based(text):

    # sports transfer (دقیق‌تر)
    if "انتقال" in text or "قرارداد" in text:
        return "sports", "football_transfer"

    # volleyball
    if "والیبال" in text:
        return "sports", "volleyball"

    # politics elections
    if "انتخابات" in text:
        return "politics", "elections"

    # government
    if "کابینه" in text or "دولت" in text or "جلسه" in text:
        return "politics", "government"

    # sports football
    if "فوتبال" in text or "لیگ" in text or "پرسپولیس" in text or "استقلال" in text:
        return "sports", "football_league"

    return None, None

# ======================
# TOP CLASSIFIER (fallback)
# ======================
def classify_top(text):
    emb = model.encode(text)
    return max(top_emb, key=lambda k: emb @ top_emb[k])

# ======================
# SUB CLASSIFIER (context-aware)
# ======================
def classify_sub(text, top):

    emb = model.encode(text)

    if top == "sports":
        return max(sports_emb, key=lambda k: emb @ sports_emb[k])

    if top == "politics":
        return max(politics_emb, key=lambda k: emb @ politics_emb[k])

    return "general"

# ======================
# PIPELINE
# ======================
for t in texts:

    top, sub = rule_based(t)

    if top is None:
        top = classify_top(t)
        sub = classify_sub(t, top)

    print(f"{top} → {sub} -> {t}")