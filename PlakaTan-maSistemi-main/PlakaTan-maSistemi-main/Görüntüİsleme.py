import cv2
import numpy as np
import os
import re
import easyocr
import tkinter as tk
from tkinter import filedialog


class TurkPlakaTanima:
    def __init__(self):
        self.min_en_boy = 2.0
        self.max_en_boy = 6.8
        self.min_alan = 1000
        self.max_alan = 150000

        self.plaka_regex = re.compile(r'^\d{2}[A-Z]{1,3}\d{2,4}$')
        self.reader = easyocr.Reader(['en'], gpu=False)

    def goruntu_yukle(self, dosya_yolu):
        if not os.path.exists(dosya_yolu):
            raise FileNotFoundError(f"Dosya bulunamadı: {dosya_yolu}")

        goruntu = cv2.imread(dosya_yolu)
        if goruntu is None:
            raise ValueError(f"Görüntü okunamadı: {dosya_yolu}")

        return goruntu

    def yeniden_boyutlandir(self, goruntu, hedef_genislik=1280):
        yukseklik, genislik = goruntu.shape[:2]
        if genislik <= hedef_genislik:
            return goruntu
        oran = hedef_genislik / float(genislik)
        return cv2.resize(goruntu, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)

    def on_isleme(self, goruntu):
        goruntu = self.yeniden_boyutlandir(goruntu)
        gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        kontrast = clahe.apply(gri)

        filtreli = cv2.bilateralFilter(kontrast, 11, 17, 17)
        return goruntu, gri, filtreli

    def kenar_haritasi(self, gri):
        medyan = np.median(gri)
        alt = int(max(0, 0.66 * medyan))
        ust = int(min(255, 1.33 * medyan))

        kenarlar = cv2.Canny(gri, alt, ust)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kenarlar = cv2.morphologyEx(kenarlar, cv2.MORPH_CLOSE, kernel, iterations=1)
        return kenarlar

    def morfolojik_harita(self, gri):
        sobel_x = cv2.Sobel(gri, cv2.CV_64F, 1, 0, ksize=3)
        sobel_x = cv2.convertScaleAbs(sobel_x)

        blur = cv2.GaussianBlur(sobel_x, (5, 5), 0)
        _, esik = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
        kapali = cv2.morphologyEx(esik, cv2.MORPH_CLOSE, kernel, iterations=2)

        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kapali = cv2.erode(kapali, kernel2, iterations=1)
        kapali = cv2.dilate(kapali, kernel2, iterations=2)
        return kapali

    def noktalari_sirala(self, pts):
        pts = pts.reshape(4, 2).astype(np.float32)
        toplam = pts.sum(axis=1)
        fark = np.diff(pts, axis=1)

        sol_ust = pts[np.argmin(toplam)]
        sag_alt = pts[np.argmax(toplam)]
        sag_ust = pts[np.argmin(fark)]
        sol_alt = pts[np.argmax(fark)]

        return np.array([sol_ust, sag_ust, sag_alt, sol_alt], dtype=np.float32)

    def perspektif_duzelt(self, goruntu, kontur):
        pts = self.noktalari_sirala(kontur)

        sol_ust, sag_ust, sag_alt, sol_alt = pts

        genislik_a = np.linalg.norm(sag_alt - sol_alt)
        genislik_b = np.linalg.norm(sag_ust - sol_ust)
        yeni_genislik = int(max(genislik_a, genislik_b))

        yukseklik_a = np.linalg.norm(sag_ust - sag_alt)
        yukseklik_b = np.linalg.norm(sol_ust - sol_alt)
        yeni_yukseklik = int(max(yukseklik_a, yukseklik_b))

        if yeni_genislik < 40 or yeni_yukseklik < 15:
            return None

        hedef = np.array([
            [0, 0],
            [yeni_genislik - 1, 0],
            [yeni_genislik - 1, yeni_yukseklik - 1],
            [0, yeni_yukseklik - 1]
        ], dtype=np.float32)

        matris = cv2.getPerspectiveTransform(pts, hedef)
        duzeltilmis = cv2.warpPerspective(goruntu, matris, (yeni_genislik, yeni_yukseklik))
        return duzeltilmis

    def bbox_kirp(self, goruntu, bbox, dolgu=6):
        x, y, w, h = bbox
        yukseklik, genislik = goruntu.shape[:2]

        x1 = max(0, x - dolgu)
        y1 = max(0, y - dolgu)
        x2 = min(genislik, x + w + dolgu)
        y2 = min(yukseklik, y + h + dolgu)

        return goruntu[y1:y2, x1:x2]

    def adaylari_bul(self, gri, kaynak_goruntu):
        kenarlar = self.kenar_haritasi(gri)
        morfolojik = self.morfolojik_harita(gri)

        adaylar = []

        for ikili in [kenarlar, morfolojik]:
            konturlar, _ = cv2.findContours(ikili.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            konturlar = sorted(konturlar, key=cv2.contourArea, reverse=True)[:80]

            for kontur in konturlar:
                alan = cv2.contourArea(kontur)
                if alan < self.min_alan or alan > self.max_alan:
                    continue

                cevre = cv2.arcLength(kontur, True)
                yaklasik = cv2.approxPolyDP(kontur, 0.02 * cevre, True)

                x, y, w, h = cv2.boundingRect(kontur)
                if h == 0:
                    continue

                oran = w / float(h)
                if not (self.min_en_boy <= oran <= self.max_en_boy):
                    continue

                kirpim = self.bbox_kirp(kaynak_goruntu, (x, y, w, h), dolgu=5)
                warp = None

                if len(yaklasik) == 4:
                    warp = self.perspektif_duzelt(kaynak_goruntu, yaklasik)

                adaylar.append({
                    "bbox": (x, y, w, h),
                    "alan": alan,
                    "oran": oran,
                    "kontur": yaklasik,
                    "kirpim": kirpim,
                    "warp": warp
                })

        adaylar.sort(key=lambda a: a["alan"], reverse=True)
        return adaylar[:20], kenarlar, morfolojik

    def ocr_onisleme_listesi(self, plaka):
        liste = []

        if plaka is None or plaka.size == 0:
            return liste

        if len(plaka.shape) == 3:
            gri = cv2.cvtColor(plaka, cv2.COLOR_BGR2GRAY)
        else:
            gri = plaka.copy()

        yukseklik, _ = gri.shape[:2]
        if yukseklik < 80:
            oran = 180 / float(yukseklik)
            gri = cv2.resize(gri, None, fx=oran, fy=oran, interpolation=cv2.INTER_CUBIC)

        gri = cv2.equalizeHist(gri)

        blur = cv2.GaussianBlur(gri, (3, 3), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        adaptif = cv2.adaptiveThreshold(
            gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 11
        )

        _, ters = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        acma = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=1)

        liste.append(gri)
        liste.append(otsu)
        liste.append(adaptif)
        liste.append(ters)
        liste.append(acma)

        return liste

    def metin_temizle(self, metin):
        metin = metin.upper()
        metin = ''.join(ch for ch in metin if ch.isalnum())
        return metin

    def mantikli_mi(self, metin):
        if len(metin) < 5 or len(metin) > 9:
            return False

        rakam = sum(c.isdigit() for c in metin)
        harf = sum(c.isalpha() for c in metin)

        if rakam < 3:
            return False
        if harf < 1:
            return False

        return True

    def gecerli_plaka_mi(self, metin):
        return self.plaka_regex.match(metin) is not None

    def karakter_duzelt(self, metin):
        if len(metin) < 5:
            return metin

        harf_to_rakam = {
            'O': '0', 'Q': '0', 'D': '0',
            'I': '1', 'L': '1',
            'S': '5',
            'B': '8',
            'G': '6',
            'Z': '2'
        }

        rakam_to_harf = {
            '0': 'O',
            '1': 'I',
            '2': 'Z',
            '5': 'S',
            '6': 'G',
            '8': 'B'
        }

        karakterler = list(metin)

        for i in range(min(2, len(karakterler))):
            if karakterler[i].isalpha() and karakterler[i] in harf_to_rakam:
                karakterler[i] = harf_to_rakam[karakterler[i]]

        adaylar = []
        for harf_sayisi in [1, 2, 3]:
            for son_rakam in [2, 3, 4]:
                if 2 + harf_sayisi + son_rakam != len(karakterler):
                    continue

                kopya = karakterler[:]

                for i in range(2, 2 + harf_sayisi):
                    if kopya[i].isdigit() and kopya[i] in rakam_to_harf:
                        kopya[i] = rakam_to_harf[kopya[i]]

                for i in range(2 + harf_sayisi, len(kopya)):
                    if kopya[i].isalpha() and kopya[i] in harf_to_rakam:
                        kopya[i] = harf_to_rakam[kopya[i]]

                aday = ''.join(kopya)
                adaylar.append(aday)

        for aday in adaylar:
            if self.gecerli_plaka_mi(aday):
                return aday

        return metin

    def easyocr_oku(self, goruntu):
        try:
            sonuc = self.reader.readtext(
                goruntu,
                detail=1,
                paragraph=False,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            )
        except Exception:
            return []

        adaylar = []
        for item in sonuc:
            if len(item) >= 3:
                _, metin, guven = item
                temiz = self.metin_temizle(metin)
                if temiz:
                    adaylar.append((temiz, float(guven)))
        return adaylar

    def aday_skorla(self, metin, guven):
        puan = guven * 100.0

        if 7 <= len(metin) <= 9:
            puan += 10
        else:
            puan -= 15

        if self.mantikli_mi(metin):
            puan += 10
        else:
            puan -= 30

        if self.gecerli_plaka_mi(metin):
            puan += 50
        else:
            puan -= 20

        return puan

    def plakayi_oku(self, plaka_goruntu):
        tum = []

        for hazir in self.ocr_onisleme_listesi(plaka_goruntu):
            ocr_sonuclari = self.easyocr_oku(hazir)

            for metin, guven in ocr_sonuclari:
                if len(metin) < 5:
                    continue

                duzeltilmis = self.karakter_duzelt(metin)

                if not self.mantikli_mi(duzeltilmis):
                    continue

                skor = self.aday_skorla(duzeltilmis, guven)
                tum.append({
                    "metin": duzeltilmis,
                    "guven": guven,
                    "skor": skor
                })

        if not tum:
            return "", 0.0, []

        birlesik = {}
        for item in tum:
            m = item["metin"]
            if m not in birlesik or item["skor"] > birlesik[m]:
                birlesik[m] = item["skor"]

        final = sorted(birlesik.items(), key=lambda x: x[1], reverse=True)
        en_iyi_metin, en_iyi_skor = final[0]

        return en_iyi_metin, en_iyi_skor, final[:5]

    def tespit_et(self, goruntu):
        orijinal, gri, islenmis = self.on_isleme(goruntu)
        adaylar, kenarlar, morfolojik = self.adaylari_bul(islenmis, orijinal)

        sonuc_goruntu = orijinal.copy()
        bulunanlar = []

        for aday in adaylar:
            denenecekler = []

            if aday["warp"] is not None and aday["warp"].size > 0:
                denenecekler.append(aday["warp"])

            if aday["kirpim"] is not None and aday["kirpim"].size > 0:
                denenecekler.append(aday["kirpim"])

            en_iyi_metin = ""
            en_iyi_skor = -999
            en_iyi_alt = []
            en_iyi_goruntu = None

            for parca in denenecekler:
                metin, skor, alt = self.plakayi_oku(parca)
                if metin and skor > en_iyi_skor:
                    en_iyi_metin = metin
                    en_iyi_skor = skor
                    en_iyi_alt = alt
                    en_iyi_goruntu = parca

            if not en_iyi_metin:
                continue

            x, y, w, h = aday["bbox"]
            bulunanlar.append({
                "metin": en_iyi_metin,
                "skor": en_iyi_skor,
                "bbox": (x, y, w, h),
                "plaka_goruntu": en_iyi_goruntu,
                "alternatifler": en_iyi_alt
            })

        bulunanlar.sort(key=lambda x: x["skor"], reverse=True)

        en_iyi = None
        if bulunanlar:
            en_iyi = bulunanlar[0]
            x, y, w, h = en_iyi["bbox"]

            cv2.rectangle(sonuc_goruntu, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(
                sonuc_goruntu,
                en_iyi["metin"],
                (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        return {
            "bulundu": en_iyi is not None,
            "en_iyi": en_iyi,
            "tum_sonuclar": bulunanlar,
            "sonuc_goruntu": sonuc_goruntu,
            "ara_adimlar": {
                "gri": gri,
                "islenmis": islenmis,
                "kenarlar": kenarlar,
                "morfolojik": morfolojik
            }
        }

    def dosyadan_tespit(self, dosya_yolu):
        goruntu = self.goruntu_yukle(dosya_yolu)
        return self.tespit_et(goruntu)


def dosya_sec():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    dosya_yolu = filedialog.askopenfilename(
        title="Plaka resmi seç",
        filetypes=[
            ("Görüntü Dosyaları", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("Tüm Dosyalar", "*.*")
        ]
    )

    root.destroy()
    return dosya_yolu


def sonucu_yazdir(sonuc):
    if sonuc["bulundu"]:
        en_iyi = sonuc["en_iyi"]
        print("\n[BAŞARILI]")
        print("Okunan plaka:", en_iyi["metin"])
        print("Skor:", round(en_iyi["skor"], 2))

        print("\nAlternatifler:")
        for i, (metin, skor) in enumerate(en_iyi["alternatifler"], start=1):
            print(f"{i}. {metin} | skor={round(skor, 2)}")
    else:
        print("\n[SONUÇ]")
        print("Geçerli plaka okunamadı.")


def gorselleri_kaydet(sonuc, secilen_dosya_yolu, klasor="cikti"):
    os.makedirs(klasor, exist_ok=True)

    temel_ad = os.path.splitext(os.path.basename(secilen_dosya_yolu))[0]

    cv2.imwrite(os.path.join(klasor, f"{temel_ad}_1_sonuc.png"), sonuc["sonuc_goruntu"])
    cv2.imwrite(os.path.join(klasor, f"{temel_ad}_2_gri.png"), sonuc["ara_adimlar"]["gri"])
    cv2.imwrite(os.path.join(klasor, f"{temel_ad}_3_islenmis.png"), sonuc["ara_adimlar"]["islenmis"])
    cv2.imwrite(os.path.join(klasor, f"{temel_ad}_4_kenarlar.png"), sonuc["ara_adimlar"]["kenarlar"])
    cv2.imwrite(os.path.join(klasor, f"{temel_ad}_5_morfolojik.png"), sonuc["ara_adimlar"]["morfolojik"])

    if sonuc["bulundu"] and sonuc["en_iyi"]["plaka_goruntu"] is not None:
        cv2.imwrite(
            os.path.join(klasor, f"{temel_ad}_6_en_iyi_plaka.png"),
            sonuc["en_iyi"]["plaka_goruntu"]
        )

    print(f"\n[BİLGİ] Çıktılar '{klasor}' klasörüne kaydedildi.")


if __name__ == "__main__":
    try:
        print("Dosya seçme penceresi açılıyor...")
        dosya_yolu = dosya_sec()

        if not dosya_yolu:
            print("[HATA] Dosya seçilmedi.")
            raise SystemExit

        print(f"Seçilen dosya: {dosya_yolu}")

        sistem = TurkPlakaTanima()
        sonuc = sistem.dosyadan_tespit(dosya_yolu)
        sonucu_yazdir(sonuc)
        gorselleri_kaydet(sonuc, dosya_yolu)

    except Exception as hata:
        print("[HATA]", hata)