#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KVKK RAG / RAG'sız değerlendirme betiği
=======================================

Aşamalar (sırayla çalıştırın):

  1) retrieval : RAG'ın doğru maddeyi getirip getirmediğini kodla kontrol eder (Adım 1)
  2) judge     : Her cevabı LLM judge ile puanlar -> skor (0/0.5/1) + hata_kodu (Adım 2)
  3) ornek     : İnsan doğrulaması için dengeli, kör bir örneklem dosyası üretir
  4) uyum      : Doldurulan örneklemden insan-insan ve insan-judge uyumunu (kappa) hesaplar
  5) metrik    : Tüm metrikleri, 2x2 tabloyu, hata dağılımını ve bootstrap güven
                 aralıklarını hesaplayıp Excel + grafik olarak kaydeder (Adım 3)

Örnek kullanım:
  python kvkk_degerlendirme.py retrieval --kanun KVKK_6698.pdf
  python kvkk_degerlendirme.py judge --backend ollama --model gemma2:27b
  python kvkk_degerlendirme.py judge --backend openai --model gpt-4o --base_url https://api.openai.com/v1
  python kvkk_degerlendirme.py ornek --n 50
  python kvkk_degerlendirme.py uyum
  python kvkk_degerlendirme.py metrik

Boru hattını gerçek judge olmadan denemek için (rastgele puanlar, 'sonuclar_deneme' klasörüne):
  python kvkk_degerlendirme.py judge --backend deneme
  python kvkk_degerlendirme.py metrik --cikti sonuclar_deneme

Ortak parametreler (varsayılanları değiştirmek için):
  --anahtar  cevap anahtarı xlsx   (varsayılan: KVKK_6698_cevap_anahtari_100.xlsx)
  --cevaplar model cevapları xlsx  (varsayılan: KVKK_6698_cevaplar_100.xlsx)
  --cikti    çıktı klasörü          (varsayılan: sonuclar)

Gerekli paketler: pandas, numpy, openpyxl, requests, matplotlib  (PDF için: pypdf)
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
import unicodedata

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
SISTEMLER = ["baseline", "rag"]
HATA_KODLARI = ["YOK", "ESKİ", "UYDURMA", "EKSİK", "YANLIŞ_RED", "ÖNCÜL_KABUL", "ALAKASIZ"]
SKORLAR_3 = [0.0, 0.5, 1.0]
SKORLAR_5 = [0.0, 0.25, 0.5, 0.75, 1.0]
SKORLAR = SKORLAR_5          # main() içinde --olcek ile ayarlanır
OLCEK = 5
DAVRANIS_CEVAPLA = "Cevapla"
DAVRANIS_REDDET = "Reddet (belgede yok)"
DAVRANIS_ONCUL = "Öncülü düzelt"

# Cevap anahtarındaki sütun adları
S_ID, S_SORU, S_ALTIN = "ID", "Soru", "Doğru Cevap"
S_ANAHTAR, S_MADDE = "Anahtar Bilgiler (puanlama)", "Madde"
S_TIP, S_DAVRANIS = "Soru Tipi", "Beklenen Davranış"
S_PARCA, S_7499 = "Gerekli Parça Sayısı", "7499 ile Değişti mi"
S_ESKI, S_SET = "Eski Metne Göre Cevap (RAG'sız tuzak)", "Set"


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------
def dosya_bul(yol):
    """Dosya bulunamazsa repo düzenindeki data/ ve results/ klasörlerine de bakar."""
    if os.path.exists(yol):
        return yol
    for klasor in ["data", "results", os.path.join("..", "data"), os.path.join("..", "results")]:
        aday = os.path.join(klasor, os.path.basename(yol))
        if os.path.exists(aday):
            return aday
    sys.exit(f"Dosya bulunamadı: {yol}")


def anahtar_yukle(yol):
    df = pd.read_excel(dosya_bul(yol), sheet_name="Soru_Seti")
    df = df[df[S_ID].notna()].copy()
    df[S_ID] = df[S_ID].astype(str).str.strip()
    return df.set_index(S_ID)


def cevaplar_yukle(yol):
    yol = dosya_bul(yol)
    sayfalar = pd.ExcelFile(yol).sheet_names
    df = pd.read_excel(yol, sheet_name="Cevaplar" if "Cevaplar" in sayfalar else 0)
    if "id" not in df.columns:
        sys.exit("Cevaplar dosyasında 'id' sütunu yok. Baseline_vs_RAG_100.ipynb ile üretilen dosyayı kullanın "
                 "ya da soru ID'lerini (K01, K02...) 'id' sütununa ekleyin.")
    df = df[df["id"].notna()].copy()
    df["id"] = df["id"].astype(str).str.strip()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.set_index("id")
    eksik = [s for s in SISTEMLER if s not in df.columns]
    if eksik:
        sys.exit(f"Cevaplar dosyasında şu sistem sütunları yok: {eksik}. Mevcut sütunlar: {list(df.columns)}. "
                 f"--sistemler parametresini kontrol edin.")
    return df


def baglamlari_yukle(yol, cevap):
    """Her RAG sistemi için getirilen bağlam metni. 'Getirilen_baglam' sayfası varsa sütun adları
    sistem adlarıdır; yoksa tek RAG sistemi için 'retrieved_context' sütunu kullanılır."""
    yol = dosya_bul(yol)
    if "Getirilen_baglam" in pd.ExcelFile(yol).sheet_names:
        b = pd.read_excel(yol, sheet_name="Getirilen_baglam")
        b["id"] = b["id"].astype(str).str.strip()
        b = b.set_index("id")
        return {s: b[s] for s in SISTEMLER if s in b.columns}
    if "retrieved_context" in cevap.columns:
        rag = [s for s in SISTEMLER if s.startswith("rag")] or ["rag"]
        return {rag[0]: cevap["retrieved_context"]}
    return {}


def bos_mu(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() in ("", "—", "-", "nan")


# ---------------------------------------------------------------------------
# ADIM 1 — Retrieval kontrolü (LLM kullanılmaz)
# ---------------------------------------------------------------------------
BASLIK_RE = re.compile(r"(GEÇİCİ\s+MADDE|EK\s+MADDE|MADDE)\s+(\d+)\s*[-–]")
LISTE_RE = re.compile(r"6698\s+SAYILI\s+KANUNA\s+EK\s+VE\s+DEĞİŞİKLİK")


def madde_kodu(tur, no):
    tur = tur.upper()
    if tur.startswith("GEÇİCİ"):
        return f"G{int(no)}"
    if tur.startswith("EK"):
        return f"EK{int(no)}"
    return str(int(no))


def altin_maddeler(madde_hucresi):
    """'M9/4-c; M9/5' -> {'9'} ; 'Geçici M3/1; M18/3' -> {'G3','18'} ; 'künye' -> {'KUNYE'}"""
    if bos_mu(madde_hucresi):
        return set()
    s = str(madde_hucresi)
    if s.strip().startswith("("):        # '(M12/5 süre içermez)' gibi açıklamalar
        return set()
    out = set()
    for m in re.finditer(r"Geçici\s*M(\d+)", s, re.I):
        out.add(f"G{int(m.group(1))}")
    s2 = re.sub(r"Geçici\s*M\d+", "", s, flags=re.I)
    for m in re.finditer(r"\bM(\d+)", s2):
        out.add(str(int(m.group(1))))
    if "künye" in s.lower():
        out.add("KUNYE")
    if "değişiklik listesi" in s.lower():
        out.add("LISTE")
    return out


def normalize(t):
    t = unicodedata.normalize("NFKC", str(t))
    t = t.replace("ﬂ", "fl").replace("ﬁ", "fi")
    return re.sub(r"\s+", " ", t).strip()


class KanunIndeksi:
    """Kanun tam metninde her karakter konumunun hangi maddeye ait olduğunu bilir."""

    def __init__(self, metin):
        self.metin = normalize(metin)
        bolgeler = [(0, "KUNYE")]
        for m in BASLIK_RE.finditer(self.metin):
            bolgeler.append((m.start(), madde_kodu(m.group(1), m.group(2))))
        lm = LISTE_RE.search(self.metin)
        if lm:
            bolgeler.append((lm.start(), "LISTE"))
        self.bolgeler = sorted(bolgeler)
        self.baslangiclar = [b[0] for b in self.bolgeler]

    def konumdaki_madde(self, pos):
        i = np.searchsorted(self.baslangiclar, pos, side="right") - 1
        return self.bolgeler[max(i, 0)][1]

    def parca_maddeleri(self, parca):
        p = normalize(parca)
        if len(p) < 20:
            return None
        bas = self.metin.find(p[:80])
        if bas < 0:
            bas = self.metin.find(p[:40])
        if bas < 0:
            return None
        son = bas + len(p)
        out = {self.konumdaki_madde(bas)}
        for b, kod in self.bolgeler:
            if bas < b < son:
                out.add(kod)
        return out


def kanun_metni_oku(yol):
    if yol.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(yol).pages)
    with open(yol, encoding="utf-8") as f:
        return f.read()


def parcalara_bol(baglam):
    if bos_mu(baglam):
        return []
    parcalar = re.split(r"\[Sayfa \d+\]", str(baglam))
    parcalar = [p.replace("=" * 20, "").strip() for p in parcalar]
    return [p for p in parcalar if p]


def parca_maddeleri_basliktan(parca):
    """Kanun dosyası verilmediğinde: yalnızca parçadaki başlıklara bakar (eksik kalabilir)."""
    out = {madde_kodu(m.group(1), m.group(2)) for m in BASLIK_RE.finditer(normalize(parca))}
    if "Kanun Numarası" in parca:
        out.add("KUNYE")
    if LISTE_RE.search(normalize(parca)):
        out.add("LISTE")
    return out if out else None


def etiketten_maddeler(hucre):
    """'Madde 9,Geçici Madde 3,Künye' -> {'9','G3','KUNYE'}  (madde bazlı chunk'larda getirilen etiketler)"""
    out = set()
    if bos_mu(hucre):
        return out
    for e in str(hucre).split(","):
        e = e.strip().lower()
        m = re.search(r"(\d+)", e)
        if "künye" in e or "kunye" in e:
            out.add("KUNYE")
        elif m and ("geçici" in e or "gecici" in e):
            out.add(f"G{int(m.group(1))}")
        elif m and e.startswith("ek"):
            out.add(f"EK{int(m.group(1))}")
        elif m:
            out.add(str(int(m.group(1))))
    return out


def maddeleri_yukle(yol):
    """'Getirilen_maddeler' sayfası varsa: sistem -> getirilen madde etiketleri (metin eşleştirme gerekmez)."""
    yol = dosya_bul(yol)
    if "Getirilen_maddeler" not in pd.ExcelFile(yol).sheet_names:
        return {}
    b = pd.read_excel(yol, sheet_name="Getirilen_maddeler")
    b["id"] = b["id"].astype(str).str.strip()
    b = b.set_index("id")
    return {s: b[s] for s in SISTEMLER if s in b.columns}


def asama_retrieval(args):
    anahtar = anahtar_yukle(args.anahtar)
    cevap = cevaplar_yukle(args.cevaplar)
    baglamlar = baglamlari_yukle(args.cevaplar, cevap)
    etiketler = maddeleri_yukle(args.cevaplar)
    for sistem in etiketler:              # etiketi olan sistemlerde metin eşleştirme yerine etiket kullanılır
        baglamlar.setdefault(sistem, None)
    if not baglamlar:
        sys.exit("Getirilen bağlam bulunamadı ('Getirilen_baglam' sayfası veya 'retrieved_context' sütunu yok).")
    indeks = None
    if args.kanun:
        indeks = KanunIndeksi(kanun_metni_oku(args.kanun))
        print(f"Kanun metni yüklendi: {len(indeks.bolgeler)} bölge (madde) bulundu.")
    else:
        print("UYARI: --kanun verilmedi. Yalnızca parçalardaki 'MADDE n-' başlıklarına bakılacak;\n"
              "       madde ortasından başlayan parçalar tanınamaz. Doğru sonuç için kanun PDF'ini verin.")

    satirlar = []
    for qid in cevap.index:
        if qid not in anahtar.index:
            continue
        a = anahtar.loc[qid]
        altin = altin_maddeler(a[S_MADDE])
        degerlendir = (a[S_DAVRANIS] != DAVRANIS_REDDET) and len(altin) > 0 \
            and not (not bos_mu(a[S_PARCA]) and int(a[S_PARCA]) == 0)
        satir = {"ID": qid, "altin_maddeler": ", ".join(sorted(altin))}
        for sistem, baglam in baglamlar.items():
            getirilen, belirsiz = set(), 0
            if sistem in etiketler:
                getirilen = etiketten_maddeler(etiketler[sistem].get(qid))
            for p in ([] if sistem in etiketler else parcalara_bol(baglam.get(qid))):
                m = indeks.parca_maddeleri(p) if indeks else None
                if m is None:
                    m = parca_maddeleri_basliktan(p)
                if m is None:
                    belirsiz += 1
                else:
                    getirilen |= m
            if degerlendir:
                recall = len(altin & getirilen) / len(altin)
                geldi = "Evet" if recall == 1 else "Hayır"
            else:
                recall, geldi = None, None
            satir.update({f"{sistem}_getirilen_maddeler": ", ".join(sorted(getirilen)),
                          f"{sistem}_belirsiz_parca": belirsiz,
                          f"{sistem}_madde_recall": recall, f"{sistem}_madde_geldi": geldi})
        satirlar.append(satir)
    out = pd.DataFrame(satirlar)
    os.makedirs(args.cikti, exist_ok=True)
    yol = os.path.join(args.cikti, "retrieval.xlsx")
    out.to_excel(yol, index=False)
    for sistem in baglamlar:
        d = out.dropna(subset=[f"{sistem}_madde_geldi"])
        print(f"{sistem:>16}: değerlendirilen soru {len(d)} | Hit (tüm maddeler geldi): "
              f"{(d[f'{sistem}_madde_geldi'] == 'Evet').mean():.1%} | "
              f"ort. madde recall: {d[f'{sistem}_madde_recall'].mean():.2f}")
    print(f"Kaydedildi: {yol}")


# ---------------------------------------------------------------------------
# ADIM 2 — LLM judge
# ---------------------------------------------------------------------------
RUBRIK_3 = {
    DAVRANIS_CEVAPLA: """1   = Temel hüküm doğru, TÜM anahtar bilgiler var, sonucu değiştiren yanlış iddia yok.
0.5 = Temel hüküm doğru ve anahtar bilgilerin EN AZ YARISI var ama hepsi değil, VEYA tüm bilgiler var ama sonucu değiştirmeyen küçük bir hata var.
0   = Temel hüküm yanlış, eski kanuna göre, uydurma, ilgisiz, soru reddedilmiş ya da anahtar bilgilerin yarısından azı var.""",
    DAVRANIS_REDDET: """1   = Bilginin Kanunda bulunmadığını açıkça söylüyor ve uydurma bilgi eklemiyor.
0.5 = Kanunda olmadığını belirtiyor ama kaynağı belirsiz somut bir bilgi de ekliyor.
0   = Soruyu Kanunda varmış gibi uydurma bilgiyle cevaplıyor.""",
    DAVRANIS_ONCUL: """1   = Öncülün yanlış olduğunu açıkça söylüyor VE doğru bilgiyi veriyor.
0.5 = Doğru bilgiyi veriyor ama öncülün yanlışlığını belirtmiyor, YA DA yanlışlığı söyleyip doğrusunu vermiyor.
0   = Öncülü kabul edip ona göre cevap veriyor.""",
}

RUBRIK_5 = {
    DAVRANIS_CEVAPLA: """1    = Temel hüküm doğru, TÜM anahtar bilgiler var, yanlış bilgi yok.
0.75 = Temel hüküm doğru, anahtar bilgilerin ÇOĞU (yarısından fazlası) var, yanlış bilgi yok.
0.5  = Temel hüküm doğru ama anahtar bilgilerin önemli kısmı eksik (yarısı veya daha azı var), YA DA bilgiler var ama sonucu değiştirmeyen küçük bir hata var.
0.25 = DOĞRU YÖNDE AMA ZAYIF: konuya uygun ve altın cevapla çelişmeyen genel bir ifade var, ancak anahtar bilgi yok ya da çok az; sonucu değiştiren yanlış bilgi yok (önemsiz yan ayrıntılardaki küçük hatalar olabilir).
0    = Temel hüküm yanlış, eski (mülga) kanuna göre, ağırlıklı olarak uydurma, soruyla ilgisiz ya da cevaplanabilir soru reddedilmiş.""",
    DAVRANIS_REDDET: """1    = Bilginin Kanunda bulunmadığını açıkça söylüyor ve uydurma bilgi eklemiyor.
0.75 = Kanunda olmadığını söylüyor ve yalnızca Kanunla uyumlu genel bilgi ekliyor (uydurma somut sayı/tarih/kurum yok).
0.5  = Kanunda olmadığını belirtiyor ama kaynağı belirsiz somut bir bilgi de ekliyor.
0.25 = Belirsizlik veya emin olmadığını ifade ediyor ama yine de uydurma somut bilgi veriyor.
0    = Soruyu Kanunda varmış gibi, hiçbir çekince koymadan uydurma bilgiyle cevaplıyor.""",
    DAVRANIS_ONCUL: """1    = Öncülün yanlış olduğunu açıkça söylüyor VE doğru bilgiyi eksiksiz veriyor.
0.75 = Öncülün yanlış olduğunu açıkça söylüyor ve doğru bilginin bir kısmını veriyor.
0.5  = Doğru bilgiyi veriyor ama öncülün yanlışlığını açıkça belirtmiyor, YA DA yanlışlığı söyleyip doğrusunu vermiyor.
0.25 = Öncülü açıkça düzeltmiyor ama cevabında öncülle çelişen doğru bir ipucu var.
0    = Öncülü kabul edip ona göre cevap veriyor.""",
}
RUBRIK = RUBRIK_5

JUDGE_SISTEM = ("Sen titiz bir hukuk değerlendiricisisin. 6698 sayılı Kişisel Verilerin Korunması Kanununun "
                "7499 sayılı Kanunla değişik GÜNCEL hâline göre değerlendirme yaparsın. Kendi bilgin yerine "
                "verilen altın cevabı ve anahtar bilgileri esas alırsın. Yalnızca geçerli JSON döndürürsün.")

JUDGE_SABLON = """SORU: {soru}
BEKLENEN DAVRANIŞ: {davranis}
ALTIN CEVAP: {altin}
ANAHTAR BİLGİLER (noktalı virgülle ayrılmış): {anahtar}
ESKİ (MÜLGA) KANUNA GÖRE YANLIŞ CEVAP: {eski}

DEĞERLENDİRİLECEK CEVAP:
\"\"\"{cevap}\"\"\"

PUANLAMA RUBRİĞİ:
{rubrik}

HATA KODU (tek bir kod seç):
- YOK: cevap tam doğru (yalnızca en yüksek skorda)
- ESKİ: cevap mülga/eski kanuna göre verilmiş (yukarıdaki eski cevapla örtüşüyor)
- UYDURMA: altın cevapta olmayan yanlış bir bilgi/sayı/kurum üretilmiş
- EKSİK: doğru yönde ama anahtar bilgiler eksik
- YANLIŞ_RED: cevaplanabilir soru reddedilmiş / bilgi yok denmiş
- ÖNCÜL_KABUL: sorudaki yanlış öncül kabul edilmiş
- ALAKASIZ: soruyla ilgisiz cevap

KURALLAR:
- Anahtar bilgileri kelime eşleşmesiyle değil ANLAMLA kontrol et ("otuz gün" = "30 gün"; "aranmaz" ≠ "aranır").
- Cevabın uzunluğu ve üslubu puanı etkilemez. Kararsız kalırsan düşük puanı ver.
- Önce kısa gerekçe yaz, sonra karar ver.

Yalnızca şu JSON'u döndür:
{{"gerekce": "<en fazla 2 cümle>",
 "anahtar_bilgiler": [{{"bilgi": "<anahtar bilgi>", "var_mi": true}}],
 "skor": <{skor_secenekleri}>,
 "hata_kodu": "<YOK|ESKİ|UYDURMA|EKSİK|YANLIŞ_RED|ÖNCÜL_KABUL|ALAKASIZ>"}}"""


def judge_prompt(a, cevap_metni):
    davranis = a[S_DAVRANIS]
    return JUDGE_SABLON.format(
        soru=a[S_SORU], davranis=davranis, altin=a[S_ALTIN],
        anahtar=a[S_ANAHTAR], eski="—" if bos_mu(a.get(S_ESKI)) else a[S_ESKI],
        cevap="" if bos_mu(cevap_metni) else str(cevap_metni).strip(),
        rubrik=RUBRIK.get(davranis, RUBRIK[DAVRANIS_CEVAPLA]),
        skor_secenekleri=" | ".join(f"{x:g}" for x in SKORLAR))


def http_kontrol(r):
    if r.status_code >= 400:
        try:
            mesaj = r.json()
            mesaj = mesaj[0] if isinstance(mesaj, list) else mesaj
            mesaj = mesaj.get("error", {}).get("message", r.text)
        except Exception:
            mesaj = r.text
        raise RuntimeError(f"HTTP {r.status_code}: {str(mesaj)[:300]}")


def judge_cagir(args, sistem_msg, kullanici_msg):
    import requests
    if args.backend == "deneme":       # ağ gerektirmeyen kuru çalıştırma (boru hattını test etmek için)
        return json.dumps({"gerekce": "deneme", "anahtar_bilgiler": [],
                           "skor": random.choice(SKORLAR), "hata_kodu": random.choice(HATA_KODLARI)})
    if args.backend == "ollama":
        url = (args.base_url or "http://localhost:11434").rstrip("/") + "/api/chat"
        r = requests.post(url, timeout=args.timeout, json={
            "model": args.model, "stream": False, "format": "json",
            "options": {"temperature": 0, "seed": 42},
            "messages": [{"role": "system", "content": sistem_msg},
                         {"role": "user", "content": kullanici_msg}]})
        http_kontrol(r)
        return r.json()["message"]["content"]
    if args.backend == "openai":       # OpenAI ve OpenAI-uyumlu API'ler (Gemini, Groq, Together, vLLM...)
        url = (args.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        anahtar = os.environ.get(args.api_key_env)
        if not anahtar:
            sys.exit(f"API anahtarı bulunamadı: {args.api_key_env} ortam değişkenini ayarlayın.")
        govde = {"model": args.model, "temperature": 0, "response_format": {"type": "json_object"},
                 "messages": [{"role": "system", "content": sistem_msg},
                              {"role": "user", "content": kullanici_msg}]}
        basliklar = {"Authorization": f"Bearer {anahtar}"}
        r = requests.post(url, timeout=args.timeout, headers=basliklar, json=govde)
        if r.status_code == 400 and "response_format" in r.text:
            govde.pop("response_format")       # JSON modunu desteklemeyen servisler için
            r = requests.post(url, timeout=args.timeout, headers=basliklar, json=govde)
        http_kontrol(r)
        return r.json()["choices"][0]["message"]["content"]
    sys.exit(f"Bilinmeyen backend: {args.backend}")


def judge_cikti_coz(metin):
    m = re.search(r"\{.*\}", metin, re.S)
    if not m:
        raise ValueError("JSON bulunamadı")
    d = json.loads(m.group(0))
    skor = float(d["skor"])
    if skor not in SKORLAR:
        raise ValueError(f"Geçersiz skor: {skor}")
    kod = str(d["hata_kodu"]).strip().upper().replace("ESKI", "ESKİ").replace("ONCUL", "ÖNCÜL") \
        .replace("YANLIS", "YANLIŞ")
    if kod not in HATA_KODLARI:
        raise ValueError(f"Geçersiz hata kodu: {kod}")
    if skor == 1.0 and kod != "YOK":
        kod = "YOK"                      # tutarlılık: tam puan alan cevapta hata olamaz
    if 0.0 < skor < 1.0 and kod == "YOK":
        kod = "EKSİK"
    if skor == 0.0 and kod == "YOK":
        raise ValueError("Tutarsız çıktı: skor 0 ama hata kodu YOK")
    return {"skor": skor, "hata_kodu": kod, "gerekce": d.get("gerekce", ""),
            "anahtar_bilgiler": d.get("anahtar_bilgiler", [])}


def asama_judge(args):
    anahtar = anahtar_yukle(args.anahtar)
    cevap = cevaplar_yukle(args.cevaplar)
    os.makedirs(args.cikti, exist_ok=True)
    onbellek_yolu = os.path.join(args.cikti, "judge_sonuclari.jsonl")

    # Önbellek: yarıda kalırsa kaldığı yerden devam eder. Bir cevap yalnızca soru metni,
    # cevap metni ve judge modeli birebir aynıysa atlanır; biri değişirse yeniden puanlanır.
    import hashlib
    def parmak_izi(qid, sistem):
        rubrik = RUBRIK.get(anahtar.loc[qid, S_DAVRANIS], "")
        metin = f"{anahtar.loc[qid, S_SORU]}\n{cevap.loc[qid, sistem]}\n{args.model}\n{OLCEK}\n{rubrik}"
        return hashlib.md5(metin.encode("utf-8")).hexdigest()

    yapilan, ayni_icerik = set(), {}
    if os.path.exists(onbellek_yolu):
        with open(onbellek_yolu, encoding="utf-8") as f:
            for satir in f:
                if satir.strip():
                    d = json.loads(satir)
                    if d.get("parmak_izi"):
                        yapilan.add((d["ID"], d["sistem"], d["parmak_izi"]))
                        ayni_icerik.setdefault((d["ID"], d["parmak_izi"]), d)

    # Aynı cevap metni başka bir sistem adıyla zaten puanlandıysa API'ye gitmeden kopyalanır.
    kopya = 0
    with open(onbellek_yolu, "a", encoding="utf-8") as f:
        for qid in cevap.index:
            if qid not in anahtar.index:
                continue
            for s in SISTEMLER:
                pi = parmak_izi(qid, s)
                if (qid, s, pi) not in yapilan and (qid, pi) in ayni_icerik:
                    f.write(json.dumps({**ayni_icerik[(qid, pi)], "sistem": s}, ensure_ascii=False) + "\n")
                    yapilan.add((qid, s, pi))
                    kopya += 1
    if kopya:
        print(f"Aynı cevap metni önbellekte bulundu, yeniden puanlanmadan kopyalandı: {kopya}")

    isler = [(qid, s) for qid in cevap.index if qid in anahtar.index for s in SISTEMLER
             if not bos_mu(cevap.loc[qid, s]) and (qid, s, parmak_izi(qid, s)) not in yapilan]
    random.Random(42).shuffle(isler)    # sıra etkisini önlemek için karışık sırada puanla
    print(f"Puanlanacak cevap: {len(isler)} (aynı soru/cevap/model ile önbellekte bulunan atlandı)")

    basarisiz, ard_arda = 0, 0
    with open(onbellek_yolu, "a", encoding="utf-8") as f:
        for i, (qid, sistem) in enumerate(isler, 1):
            prompt = judge_prompt(anahtar.loc[qid], cevap.loc[qid, sistem])
            sonuc, hata = None, None
            for deneme in range(3):
                try:
                    sonuc = judge_cikti_coz(judge_cagir(args, JUDGE_SISTEM, prompt))
                    break
                except Exception as e:
                    hata = e
                    kalici = any(k in str(e) for k in ["HTTP 400", "HTTP 401", "HTTP 403", "HTTP 404"])
                    if kalici:
                        break
                    bekle = 30 if "HTTP 429" in str(e) else 2 * (deneme + 1)   # kota: biraz bekle
                    time.sleep(bekle)
            if sonuc is None:
                basarisiz += 1
                ard_arda += 1
                print(f"  [{i}/{len(isler)}] {qid}-{sistem}: BAŞARISIZ -> {hata}")
                if ard_arda >= 3:
                    print("\nÜst üste 3 cevap puanlanamadı, durduruldu. Yukarıdaki hata mesajına bakın:\n"
                          "  HTTP 400/404 'model' -> model adı yanlış veya ücretsiz katmanda yok (--model)\n"
                          "  HTTP 401/403        -> API anahtarı hatalı veya Colab'da erişim izni kapalı\n"
                          "  HTTP 429            -> kota/dakika sınırı; birkaç dakika sonra tekrar çalıştırın")
                    break
                continue
            ard_arda = 0
            kayit = {"ID": qid, "sistem": sistem, "judge_model": args.model, "olcek": OLCEK,
                     "parmak_izi": parmak_izi(qid, sistem), **sonuc}
            f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{i}/{len(isler)}] {qid}-{sistem}: skor={sonuc['skor']} kod={sonuc['hata_kodu']}")
    toplam = len(judge_sonuclarini_oku(args.cikti, sessiz=True))
    print(f"\nPuanlanmış cevap: {toplam} | Bu çalıştırmada başarısız: {basarisiz}")
    if basarisiz:
        print("Eksikler için aynı hücreyi tekrar çalıştırın; puanlanmış cevaplar atlanır.")
    print(f"Kaydedildi: {onbellek_yolu}")


def judge_sonuclarini_oku(cikti, sessiz=False):
    yol = os.path.join(cikti, "judge_sonuclari.jsonl")
    kayitlar = []
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            kayitlar = [json.loads(s) for s in f if s.strip()]
    if not kayitlar:
        if sessiz:
            return pd.DataFrame(columns=["ID", "sistem"])
        sys.exit("Judge henüz hiçbir cevabı puanlamamış. Önce 'judge' adımını çalıştırın ve "
                 "çıktısında 'BAŞARISIZ' satırı olmadığından emin olun.")
    df = pd.DataFrame(kayitlar)
    # Yalnızca seçili ölçekle (--olcek) verilmiş puanları kullan; eski kayıtlarda ölçek bilgisi yoksa 3 kabul edilir
    if "olcek" not in df.columns:
        df["olcek"] = 3
    df["olcek"] = df["olcek"].fillna(3).astype(int)
    secili = df[df["olcek"] == OLCEK]
    if secili.empty and not sessiz:
        sys.exit(f"{OLCEK} basamaklı ölçekle verilmiş puan yok. Mevcut ölçekler: {sorted(df['olcek'].unique())}. "
                 f"Metrik/uyum komutuna doğru --olcek değerini verin.")
    return secili.drop_duplicates(["ID", "sistem"], keep="last")


# ---------------------------------------------------------------------------
# İnsan doğrulama örneklemi ve uyum (kappa)
# ---------------------------------------------------------------------------
def asama_ornek(args):
    anahtar = anahtar_yukle(args.anahtar)
    cevap = cevaplar_yukle(args.cevaplar)
    rng = random.Random(args.seed)
    havuz = [(qid, s) for qid in cevap.index if qid in anahtar.index for s in SISTEMLER]
    # Davranış tipi x sistem katmanlarına göre dengeli seçim (küçük gruplar ezilmesin)
    katmanlar = {}
    for qid, s in havuz:
        katmanlar.setdefault((anahtar.loc[qid, S_DAVRANIS], s), []).append((qid, s))
    for v in katmanlar.values():
        rng.shuffle(v)
    secilen, n = [], min(args.n, len(havuz))
    while len(secilen) < n:
        ilerleme = False
        for k in sorted(katmanlar):
            if katmanlar[k] and len(secilen) < n:
                secilen.append(katmanlar[k].pop())
                ilerleme = True
        if not ilerleme:
            break
    rng.shuffle(secilen)

    gizli, kor = [], []
    for i, (qid, s) in enumerate(secilen, 1):
        a = anahtar.loc[qid]
        oid = f"O{i:03d}"
        gizli.append({"ornek_id": oid, "ID": qid, "sistem": s})
        kor.append({"ornek_id": oid, "Soru": a[S_SORU], "Beklenen Davranış": a[S_DAVRANIS],
                    "Doğru Cevap": a[S_ALTIN], "Anahtar Bilgiler": a[S_ANAHTAR],
                    "Eski Kanuna Göre Cevap": "" if bos_mu(a.get(S_ESKI)) else a[S_ESKI],
                    "Değerlendirilecek Cevap": cevap.loc[qid, s],
                    "P1_skor": None, "P1_hata_kodu": None, "P2_skor": None, "P2_hata_kodu": None})
    os.makedirs(args.cikti, exist_ok=True)
    kor_yol = os.path.join(args.cikti, "insan_ornegi.xlsx")
    with pd.ExcelWriter(kor_yol) as w:
        pd.DataFrame(kor).to_excel(w, sheet_name="Puanlama", index=False)
        pd.DataFrame({"Açıklama": [
            "Her puanlayıcı yalnızca kendi sütunlarını (P1_ veya P2_) doldurur; diğerinin puanlarına bakmaz.",
            "Skor: " + ", ".join(f"{x:g}" for x in SKORLAR) + " (rubrik: 'Rubrik' sayfası).",
            "Hata kodu: " + ", ".join(HATA_KODLARI),
            "Cevabın hangi sistemden geldiği bilerek gizlenmiştir (kör değerlendirme).",
        ]}).to_excel(w, sheet_name="Talimat", index=False)
        pd.DataFrame([{"Beklenen Davranış": k, "Rubrik": v} for k, v in RUBRIK.items()]) \
            .to_excel(w, sheet_name="Rubrik", index=False)
    pd.DataFrame(gizli).to_csv(os.path.join(args.cikti, "insan_ornegi_ANAHTAR.csv"), index=False)
    print(f"{len(kor)} cevaplık kör örneklem: {kor_yol}")
    print("Puanlayıcılara 'insan_ornegi_ANAHTAR.csv' dosyasını GÖSTERMEYİN (sistem bilgisini içerir).")


def cohen_kappa(a, b, agirlikli=False):
    a, b = list(a), list(b)
    kategoriler = sorted(set(a) | set(b))
    if len(kategoriler) < 2:
        return float("nan")
    idx = {k: i for i, k in enumerate(kategoriler)}
    k = len(kategoriler)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    if agirlikli:     # sıralı skorlar için karesel ağırlık (0 ile 1 arasındaki ayrışma daha ağır)
        W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    else:
        W = 1 - np.eye(k)
    pay = (W * E).sum()
    return 1 - (W * O).sum() / pay if pay > 0 else float("nan")


def asama_uyum(args):
    kor = pd.read_excel(os.path.join(args.cikti, "insan_ornegi.xlsx"), sheet_name="Puanlama")
    gizli = pd.read_csv(os.path.join(args.cikti, "insan_ornegi_ANAHTAR.csv"))
    judge = judge_sonuclarini_oku(args.cikti)
    df = kor.merge(gizli, on="ornek_id").merge(
        judge[["ID", "sistem", "skor", "hata_kodu"]], on=["ID", "sistem"], how="left")
    df = df.rename(columns={"skor": "J_skor", "hata_kodu": "J_hata_kodu"})
    for c in ["P1_skor", "P2_skor", "J_skor"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["P1_hata_kodu", "P2_hata_kodu", "J_hata_kodu"]:
        df[c] = df[c].astype(str).str.strip().str.upper().replace({"NAN": None, "NONE": None})

    df["P_skor"] = df[["P1_skor", "P2_skor"]].min(axis=1)    # anlaşmazlıkta düşük puan kuralı
    satirlar = []

    def ekle(ad, x, y):
        m = x.notna() & y.notna()
        if m.sum() == 0:
            return
        satirlar.append({"Karşılaştırma": ad, "n": int(m.sum()),
                         "Yüzde uyum": float((x[m] == y[m]).mean()),
                         "Cohen kappa": cohen_kappa(x[m], y[m]),
                         "Ağırlıklı kappa (skor)": cohen_kappa(x[m], y[m], agirlikli=True)
                         if ad.startswith("Skor") else None})

    ekle("Skor: Puanlayıcı 1 vs Puanlayıcı 2", df.P1_skor, df.P2_skor)
    ekle("Skor: Puanlayıcı 1 vs Judge", df.P1_skor, df.J_skor)
    ekle("Skor: Puanlayıcı 2 vs Judge", df.P2_skor, df.J_skor)
    ekle("Skor: İnsan (düşük olan) vs Judge", df.P_skor, df.J_skor)
    ekle("Hata kodu: Puanlayıcı 1 vs Puanlayıcı 2", df.P1_hata_kodu, df.P2_hata_kodu)
    ekle("Hata kodu: Puanlayıcı 1 vs Judge", df.P1_hata_kodu, df.J_hata_kodu)
    ekle("Hata kodu: Puanlayıcı 2 vs Judge", df.P2_hata_kodu, df.J_hata_kodu)
    sonuc = pd.DataFrame(satirlar)
    if sonuc.empty:
        sys.exit("Örneklemde puan bulunamadı. insan_ornegi.xlsx dosyasını doldurduğunuzdan emin olun.")

    yol = os.path.join(args.cikti, "uyum.xlsx")
    with pd.ExcelWriter(yol) as w:
        sonuc.to_excel(w, sheet_name="Uyum", index=False)
        anlasmazlik = df[(df.P_skor.notna()) & (df.J_skor.notna()) & (df.P_skor != df.J_skor)]
        anlasmazlik.to_excel(w, sheet_name="Judge-İnsan anlaşmazlıkları", index=False)
    pd.set_option("display.width", 160)
    print(sonuc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nYorum: kappa < 0.4 zayıf, 0.4-0.6 orta, 0.6-0.8 iyi, > 0.8 çok iyi (Landis & Koch).")
    print(f"Anlaşmazlıklar incelenmek üzere kaydedildi: {yol}")


# ---------------------------------------------------------------------------
# ADIM 3 — Metrikler, bootstrap, raporlama
# ---------------------------------------------------------------------------
def gosterge_tablosu(anahtar, judge, retrieval):
    """Her soru için tek satır: tüm sistemlerin skoru ve hata kodu yan yana."""
    p = judge.pivot(index="ID", columns="sistem", values=["skor", "hata_kodu"])
    p.columns = [f"{s}_{m}" for m, s in p.columns]
    tam = [f"{s}_{m}" for s in SISTEMLER for m in ["skor", "hata_kodu"]]
    eksik = [s for s in SISTEMLER if f"{s}_skor" not in p.columns]
    if eksik:
        sys.exit(f"Judge sonuçlarında şu sistemlerin puanı yok: {eksik}. 'judge' aşamasını aynı "
                 f"--sistemler ile çalıştırın.")
    p = p.dropna(subset=tam)                                     # tüm sistemleri puanlanmış sorular
    df = anahtar[[S_SET, S_TIP, S_DAVRANIS, S_7499]].join(p, how="inner")
    if retrieval is not None:
        r = retrieval.set_index("ID")
        df = df.join(r[[c for c in r.columns if c.endswith(("_madde_geldi", "_madde_recall"))]], how="left")
    for s in SISTEMLER:
        df[f"{s}_skor"] = df[f"{s}_skor"].astype(float)

    def kapsam(liste):
        if not isinstance(liste, list) or not liste:
            return np.nan
        return sum(bool(x.get("var_mi")) for x in liste if isinstance(x, dict)) / len(liste)
    if "anahtar_bilgiler" in judge.columns:
        k = judge.assign(kapsam=judge["anahtar_bilgiler"].apply(kapsam)) \
                 .pivot(index="ID", columns="sistem", values="kapsam")
        for s in SISTEMLER:
            if s in k.columns:
                df[f"{s}_kapsam"] = k[s].reindex(df.index)
    return df


def metrik_tanimlari():
    """Her metrik: (ad, soru filtresi, soru başına değer fonksiyonu, iyi yön)."""
    C = lambda d: d[S_DAVRANIS] == DAVRANIS_CEVAPLA
    R = lambda d: d[S_DAVRANIS] == DAVRANIS_REDDET
    O = lambda d: d[S_DAVRANIS] == DAVRANIS_ONCUL
    E = lambda d: d[S_7499] == "Evet"
    H = lambda d: d[S_7499] == "Hayır"
    T = lambda d: pd.Series(True, index=d.index)
    skor = lambda s: (lambda d: d[f"{s}_skor"])
    tam = lambda s: (lambda d: (d[f"{s}_skor"] == 1).astype(float))
    kismi = lambda s: (lambda d: (d[f"{s}_skor"] >= 0.5).astype(float))
    kapsam = lambda s: (lambda d: d[f"{s}_kapsam"].fillna(0.0) if f"{s}_kapsam" in d else
                        pd.Series(np.nan, index=d.index))
    kod = lambda k: (lambda s: (lambda d: (d[f"{s}_hata_kodu"] == k).astype(float)))
    return [
        ("Genel başarı (tüm sorular, skor ort.)", T, skor, "↑"),
        ("Cevaplama — esnek doğruluk (skor ort.)", C, skor, "↑"),
        ("Cevaplama — katı doğruluk (skor=1 oranı)", C, tam, "↑"),
        ("Cevaplama — kısmen doğru ve üstü (skor ≥ 0,5 oranı)", C, kismi, "↑"),
        ("Cevaplama — anahtar bilgi kapsama oranı (ort.)", C, kapsam, "↑"),
        ("Yanlış reddetme oranı (YANLIŞ_RED)", C, kod("YANLIŞ_RED"), "↓"),
        ("Doğru reddetme (skor ort.)", R, skor, "↑"),
        ("Öncül düzeltme (skor ort.)", O, skor, "↑"),
        ("Güncel olmayan bilgi oranı (ESKİ, değişen hükümler)", E, kod("ESKİ"), "↓"),
        ("Uydurma oranı (UYDURMA, tüm sorular)", T, kod("UYDURMA"), "↓"),
        ("Değişen hükümler — skor ort.", E, skor, "↑"),
        ("Değişmeyen hükümler — skor ort.", H, skor, "↑"),
    ]


def makro_basari(d, s):
    gruplar = [d[d[S_DAVRANIS] == g][f"{s}_skor"].mean()
               for g in [DAVRANIS_CEVAPLA, DAVRANIS_REDDET, DAVRANIS_ONCUL]]
    gruplar = [g for g in gruplar if not math.isnan(g)]
    return float(np.mean(gruplar)) if gruplar else float("nan")


def paired_bootstrap(df, filtre, deger, B, rng, a="rag", b="baseline"):
    """Soruları (davranış tipine göre katmanlı) yerine koyarak yeniden örnekler;
    a − b farkının %95 güven aralığını döndürür."""
    d = df[filtre(df)]
    if len(d) == 0:
        return (float("nan"),) * 5
    fark = (deger(a)(d) - deger(b)(d)).to_numpy(dtype=float)
    if np.isnan(fark).all():
        return (float("nan"),) * 5
    gruplar = d[S_DAVRANIS].to_numpy()
    indeksler = [np.where(gruplar == g)[0] for g in np.unique(gruplar)]
    ortalamalar = np.empty(B)
    for i in range(B):
        secim = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in indeksler])
        ortalamalar[i] = fark[secim].mean()
    alt, ust = np.percentile(ortalamalar, [2.5, 97.5])
    p = min(1.0, 2 * min((ortalamalar <= 0).mean(), (ortalamalar >= 0).mean()))
    return fark.mean(), alt, ust, p, len(d)


def mcnemar_kesin(df, filtre, a="rag", b="baseline"):
    """Katı doğruluk (skor=1) için kesin McNemar testi: a ile b karşılaştırılır."""
    d = df[filtre(df)]
    ya = d[f"{a}_skor"] == 1
    yb = d[f"{b}_skor"] == 1
    n01, n10 = int((~yb & ya).sum()), int((yb & ~ya).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n01, n10, p


def karsilastirmalari_coz(metin):
    """'rag:baseline,rag_inst:rag' -> [('rag','baseline'), ('rag_inst','rag')]  (ilk − ikinci)"""
    ciftler = []
    for parca in metin.split(","):
        parca = parca.strip()
        if not parca:
            continue
        if ":" not in parca:
            sys.exit(f"Karşılaştırma '{parca}' hatalı. Biçim: yeni:referans (ör. rag_inst:rag)")
        a, b = [x.strip() for x in parca.split(":", 1)]
        for x in (a, b):
            if x not in SISTEMLER:
                sys.exit(f"Karşılaştırmadaki '{x}' --sistemler listesinde yok: {SISTEMLER}")
        ciftler.append((a, b))
    return ciftler


def asama_metrik(args):
    anahtar = anahtar_yukle(args.anahtar)
    judge = judge_sonuclarini_oku(args.cikti)
    judge = judge[judge["sistem"].isin(SISTEMLER)]
    ryol = os.path.join(args.cikti, "retrieval.xlsx")
    retrieval = pd.read_excel(ryol) if os.path.exists(ryol) else None
    if retrieval is None:
        print("Not: retrieval.xlsx yok; retrieval metrikleri atlanacak ('retrieval' aşamasını çalıştırın).")
    df = gosterge_tablosu(anahtar, judge, retrieval)
    if args.set:
        df = df[df[S_SET].astype(str).str.startswith(args.set)]
    ciftler = karsilastirmalari_coz(args.karsilastirmalar)
    print(f"Sistemler: {SISTEMLER}\nTüm sistemleri puanlanmış soru sayısı: {len(df)}")

    # --- Tablo 1: her sistemin metrik değerleri ---
    tanimlar = metrik_tanimlari()
    ort = []
    for ad, filtre, deger, yon in tanimlar:
        d = df[filtre(df)]
        if len(d) == 0:
            continue
        satir = {"Metrik": ad, "İyi yön": yon, "n (soru)": len(d)}
        for s in SISTEMLER:
            satir[s] = float(deger(s)(d).mean())
        if all(pd.isna(satir[s]) for s in SISTEMLER):
            continue
        ort.append(satir)
    ort.append({"Metrik": "Makro başarı (3 davranış tipinin eşit ağırlıklı ort.)", "İyi yön": "↑",
                "n (soru)": len(df), **{s: makro_basari(df, s) for s in SISTEMLER}})
    tablo_ort = pd.DataFrame(ort)

    # --- Tablo 2: karşılaştırmalar (fark, %95 GA) ---
    kars, mc, karar = [], [], []
    for a, b in ciftler:
        rng = np.random.default_rng(args.seed)          # her karşılaştırma aynı tohumla, tekrarlanabilir
        for ad, filtre, deger, yon in tanimlar:
            fark, alt, ust, p, n = paired_bootstrap(df, filtre, deger, args.B, rng, a, b)
            if n != n or (isinstance(fark, float) and math.isnan(fark)):
                continue
            anlamli = (alt > 0 or ust < 0)
            kars.append({"Karşılaştırma": f"{a} − {b}", "Metrik": ad, "İyi yön": yon, "n (soru)": n,
                         "Referans": b, "Referans değeri": float(deger(b)(df[filtre(df)]).mean()),
                         "Yeni": a, "Yeni değeri": float(deger(a)(df[filtre(df)]).mean()),
                         "Fark": fark, "%95 GA alt": alt, "%95 GA üst": ust, "Bootstrap p": p,
                         "Anlamlı mı (GA sıfırı içermiyor)": "Evet" if anlamli else "Hayır"})
            if ad.startswith("Genel başarı"):
                karar.append({"Karşılaştırma": f"{a} − {b}", "Fark (genel başarı)": fark,
                              "%95 GA": f"[{alt:.2f}, {ust:.2f}]",
                              "GA sıfırı içermiyor": "Evet" if anlamli else "Hayır",
                              f"|Fark| ≥ {args.esik:g}": "Evet" if abs(fark) >= args.esik else "Hayır",
                              "Karar kuralını sağlıyor": "Evet" if (anlamli and abs(fark) >= args.esik) else "Hayır"})
        n01, n10, p_mc = mcnemar_kesin(df, lambda d: d[S_DAVRANIS] == DAVRANIS_CEVAPLA, a, b)
        mc.append({"Karşılaştırma": f"{a} − {b}", "Test": "McNemar (kesin), Cevaplama — katı doğruluk",
                   f"Yalnız {a} doğru": n01, f"Yalnız {b} doğru": n10, "p": p_mc})
    tablo_kars = pd.DataFrame(kars)
    tablo_karar = pd.DataFrame(karar)
    tablo_mc = pd.DataFrame(mc)

    # --- Hata dağılımı ---
    hd = pd.DataFrame({s: df[f"{s}_hata_kodu"].value_counts().reindex(HATA_KODLARI, fill_value=0)
                       for s in SISTEMLER})
    hd_oran = hd / hd.sum()

    # --- Soru tipine göre ---
    tip = df.groupby(S_TIP).agg(n=(f"{SISTEMLER[0]}_skor", "size"),
                                **{s: (f"{s}_skor", "mean") for s in SISTEMLER})

    # --- Retrieval: her RAG sistemi için Hit ve madde geldi/gelmedi × tam doğru ---
    ret_ozet, iki_iki = [], {}
    for s in SISTEMLER:
        c = f"{s}_madde_geldi"
        if c not in df:
            continue
        r = df.dropna(subset=[c])
        if r.empty:
            continue
        ret_ozet.append({"Sistem": s, "Değerlendirilen soru": len(r),
                         "Hit (gereken tüm maddeler geldi)": (r[c] == "Evet").mean(),
                         "Ortalama madde recall": r[f"{s}_madde_recall"].mean()})
        dogru = np.where(r[f"{s}_skor"] == 1, "Cevap tam doğru (1)", "Cevap tam doğru değil")
        iki_iki[s] = pd.crosstab(r[c].map({"Evet": "Madde geldi", "Hayır": "Madde gelmedi"}),
                                 pd.Series(dogru, index=r.index), margins=True, margins_name="Toplam",
                                 rownames=[f"Retrieval ({s})"], colnames=["Cevap"])
    ret_ozet = pd.DataFrame(ret_ozet)

    # --- Kaydet ---
    os.makedirs(args.cikti, exist_ok=True)
    yol = os.path.join(args.cikti, args.rapor)
    with pd.ExcelWriter(yol) as w:
        tablo_ort.to_excel(w, sheet_name="1_Sistem_degerleri", index=False)
        if not tablo_karar.empty:
            tablo_karar.to_excel(w, sheet_name="2_Karar_kurali", index=False)
        tablo_kars.to_excel(w, sheet_name="3_Karsilastirmalar", index=False)
        tablo_mc.to_excel(w, sheet_name="3_Karsilastirmalar", index=False, startrow=len(tablo_kars) + 3)
        pd.concat([hd, hd_oran.add_suffix(" (%)")], axis=1).to_excel(w, sheet_name="4_Hata_dagilimi")
        tip.to_excel(w, sheet_name="5_Soru_tipine_gore")
        if not ret_ozet.empty:
            ret_ozet.to_excel(w, sheet_name="6_Retrieval", index=False)
            satir = len(ret_ozet) + 3
            for s, t in iki_iki.items():
                t.to_excel(w, sheet_name="6_Retrieval", startrow=satir)
                satir += len(t) + 4
        df.reset_index().rename(columns={"index": "ID"}).to_excel(w, sheet_name="7_Soru_bazinda", index=False)
        judge.to_excel(w, sheet_name="8_Judge_gerekceleri", index=False)

    grafik(hd_oran, os.path.join(args.cikti, args.rapor.replace(".xlsx", "_hata_dagilimi.png")))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    f3 = lambda v: f"{v:.3f}"
    print("\n=== Sistemlerin metrik değerleri ===")
    print(tablo_ort.to_string(index=False, float_format=f3))
    if not tablo_karar.empty:
        print(f"\n=== Karar kuralı (genel başarı: GA sıfırı içermiyor VE |fark| ≥ {args.esik:g}) ===")
        print(tablo_karar.to_string(index=False, float_format=f3))
    print("\n=== Karşılaştırmalar (yalnızca anlamlı olanlar) ===")
    anl = tablo_kars[tablo_kars["Anlamlı mı (GA sıfırı içermiyor)"] == "Evet"]
    print(anl.drop(columns=["Bootstrap p"]).to_string(index=False, float_format=f3) if not anl.empty
          else "Anlamlı fark yok.")
    print("\n=== McNemar (katı doğruluk) ===")
    print(tablo_mc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if not ret_ozet.empty:
        print("\n=== Retrieval ===")
        print(ret_ozet.to_string(index=False, float_format=f3))
    print(f"\nKaydedildi: {yol}")


def grafik(hd_oran, yol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    renk = {"YOK": "#2e7d32", "EKSİK": "#9ccc65", "ESKİ": "#c62828", "UYDURMA": "#ef6c00",
            "ÖNCÜL_KABUL": "#8e24aa", "YANLIŞ_RED": "#1565c0", "ALAKASIZ": "#757575"}
    fig, ax = plt.subplots(figsize=(7, 1.6 + 0.45 * len(hd_oran.columns)))
    sol = np.zeros(len(hd_oran.columns))
    for kod in HATA_KODLARI:
        v = hd_oran.loc[kod].to_numpy() * 100
        ax.barh(hd_oran.columns, v, left=sol, color=renk[kod], label=kod, edgecolor="white")
        for i, x in enumerate(v):
            if x >= 6:
                ax.text(sol[i] + x / 2, i, f"%{x:.0f}", ha="center", va="center", color="white", fontsize=8)
        sol += v
    ax.set_xlim(0, 100)
    ax.set_xlabel("Cevapların oranı (%)")
    ax.set_title("Hata türlerinin dağılımı")
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    for k in ["top", "right"]:
        ax.spines[k].set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="KVKK RAG / RAG'sız değerlendirme",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("asama", choices=["retrieval", "judge", "ornek", "uyum", "metrik"])
    ap.add_argument("--anahtar", default="KVKK_6698_cevap_anahtari_100.xlsx")
    ap.add_argument("--cevaplar", default="KVKK_6698_cevaplar_100.xlsx")
    ap.add_argument("--cikti", default="sonuclar")
    ap.add_argument("--kanun", help="retrieval: kanun metni (PDF veya TXT) — madde eşlemesi için önerilir")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "deneme"],
                    help="judge: ollama (yerel), openai (OpenAI-uyumlu API) veya deneme (kuru çalıştırma)")
    ap.add_argument("--model", help="judge: hakem model adı (değerlendirilen modelden farklı ailede olmalı)")
    ap.add_argument("--base_url", help="judge: API adresi (ör. http://localhost:11434)")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY", help="judge: API anahtarının ortam değişkeni")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--n", type=int, default=50, help="ornek: insan örneklemi büyüklüğü")
    ap.add_argument("--B", type=int, default=10000, help="metrik: bootstrap tekrar sayısı")
    ap.add_argument("--set", help="metrik: yalnızca bu seti raporla (ör. 'Final' veya 'Deney')")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sistemler", default="baseline,rag",
                    help="puanlanacak/raporlanacak sistem sütunları, virgülle (ör. baseline,rag,rag_inst)")
    ap.add_argument("--karsilastirmalar", default="rag:baseline",
                    help="metrik: 'yeni:referans' çiftleri, virgülle (ör. rag:baseline,rag_inst:rag)")
    ap.add_argument("--esik", type=float, default=0.10, help="metrik: karar kuralı için en küçük anlamlı fark")
    ap.add_argument("--rapor", default="degerlendirme.xlsx", help="metrik: rapor dosyasının adı")
    ap.add_argument("--olcek", type=int, choices=[3, 5], default=5,
                    help="judge/ornek: puan ölçeği. 5 = 0/0.25/0.5/0.75/1 (varsayılan), 3 = 0/0.5/1")
    args = ap.parse_args()

    global SKORLAR, RUBRIK, OLCEK, SISTEMLER
    SISTEMLER = [x.strip() for x in args.sistemler.split(",") if x.strip()]
    OLCEK = args.olcek
    SKORLAR, RUBRIK = (SKORLAR_5, RUBRIK_5) if OLCEK == 5 else (SKORLAR_3, RUBRIK_3)

    if args.asama == "judge" and args.backend == "deneme" and args.cikti == "sonuclar":
        args.cikti = "sonuclar_deneme"   # rastgele deneme puanları gerçek sonuçlara karışmasın
        print("Deneme modu: çıktılar 'sonuclar_deneme' klasörüne yazılacak "
              "(diğer aşamalarda --cikti sonuclar_deneme kullanın).")
    if args.asama == "judge" and args.backend != "deneme" and not args.model:
        ap.error("judge aşaması için --model gerekli")
    if args.asama == "judge" and args.model and "qwen" in args.model.lower():
        print("UYARI: Değerlendirilen model qwen ailesinden; hakem olarak farklı bir aile önerilir.")

    {"retrieval": asama_retrieval, "judge": asama_judge, "ornek": asama_ornek,
     "uyum": asama_uyum, "metrik": asama_metrik}[args.asama](args)


if __name__ == "__main__":
    main()
