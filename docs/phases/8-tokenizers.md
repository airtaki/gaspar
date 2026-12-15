# 8. fázis – Tokenizálók

**Feladat:** ábécé, szótag, saját BPE (512/1024/2048), összevetés bit/karakterben; BPE-dropout. **Szkriptek:** `14_tokenizers.py`.

## 8a – A tokenizálók elkészítése és elemzése

(`uv run scripts/14_tokenizers.py`, napló: `outputs/tokenizers.log`).
Kód: `gaspar/tokenizer.py` (közös alap: a szótár szövegdarabok listája, a dekódolás összefűzés, így a
kódolás veszteségmentes – a teljes korpuszon ellenőrizve). Előzetes darabolás a szótagnál és a BPE-nél
azonos: szó a szó előtti szóközzel (`␣Isten`), számjegysor, egyéb karakter; tokenek szóhatáron át nem
keletkeznek. A tokenizált adat: `data/tok_<név>/` (uint16, `meta.json`-ban a karakter- és tokenszám).

| név | szótár | val token | kar./token | egykarakteres tokenek | ritka (< 10×) | batch a 8b-ben |
|---|---|---|---|---|---|---|
| char | 90 | 407 215 | 1,00 | 100% | 3 | 64 |
| alpha | 109 | 394 752 | 1,03 | 96,8% | 9 | 62 |
| syl1024 | 1024 | 190 730 | 2,14 | 39,0% | 3 | 30 |
| syl2048 | 2048 | 165 780 | 2,46 | 23,7% | 3 | 26 |
| bpe512 | 512 | 181 593 | 2,24 | 30,5% | 10 | 29 |
| bpe1024 | 1024 | 152 531 | 2,67 | 23,8% | 17 | 24 |
| bpe2048 | 2048 | 131 629 | 3,09 | 21,1% | 48 | 21 |

- **Tömörítés:** azonos szótárméretnél a BPE tömörebb (1024: 2,67 vs 2,14 kar./token), mert szabadon
  választhat egységet; a szótag kötött határai miatt kevésbé. A tanítószövegben 7 287 féle szótag van:
  az 1024-es szótár a validáció szótag-előfordulásainak 90,2%-át, a 2048-as 96,8%-át fedi le.
- **A BPE újra felfedezi az ábécét:** az *sz* a 4., a *gy* a 10., a *cs* a 49., a *ny* a 123. összevonás;
  a ritkábbak később (*zs* 166., *cz* 202., *ty* 209., *ly* 416.), a *dz* soha. Az első 40 összevonás
  zöme szókezdet (`␣a`, `␣m`, `␣az`, `␣és`, `␣meg`) és gyakori betűpár; a *nak* már a 25.
- **Toldalékok önálló tokenként (bpe2048):** *nak* 25., *nek* 44., *ett* 77., *ség* 102., *ott* 105.,
  *ság* 118., *ben* 124., *ban* 157. … *nél* 1235.; a *höz* nincs. A BPE tehát a gyakori toldalékokat
  megtalálja, de a magánhangzó-harmónia párjait (*ban/ben*, *nál/nél*) egymástól függetlenül, különböző
  gyakorisággal tanulja.
- **Jellemző bontások** (szótag 2048 / BPE 1024 / BPE 2048):
  *asszonyoknak* → `as|szo|nyok|nak` / `asszony|oknak` / `asszony|oknak`;
  *igazságot* → `i|ga|zsá|got` / `igaz|ságot` / `igaz|ságot`;
  *megértették* → `me|gér|tet|ték` / `meg|ért|ett|ék` / `meg|ért|ették`;
  *házaitokban* → `há|za|i|tok|ban` / `ház|ait|ok|ban` / `ház|ait|okban`;
  *királylyal* → `ki|rály|l|y|a|l` / `király|ly|al` / `király|ly|al`.
  A BPE magától morfémahatárokat talál (*igaz|ság*, *meg|ért*), ahol a hangtani szótagolás téved; a régies
  toldalékos kettőzés (*király-lyal*) viszont mindkettőnek ritka – a szótagnál betűkre esik szét.
- **Nagybetűk:** a BPE-ben a ` Legyen` `␣L|egyen` lesz – a nagybetűs szókezdet ritka, ezért levágja, és
  a szó többi része a kisbetűs alakokból ismert tokenekre bomlik. A szótagnál `␣Le|gyen`.
- **A 8b beállítása:** azonos modell (6×6×384), kontextus 256 token, 5000 lépés, bfloat16, és lépésenként
  azonos karakterszám (64 × 256 = 16 384) – a batch méretét a tömörítéshez igazítjuk (utolsó oszlop).
  Így a végigolvasások száma is azonos (≈ 23). Összehasonlítási alap: a `bf16` futás (1,473 bit/karakter).

## 8b – Tanítás és összevetés

(`uv run scripts/13_compare.py --groups 9,11 --baseline bf16`; napló:
`outputs/experiments_g11.log`). Minden loss **nat/karakter**: a tokenek loss-át összeadjuk, és a lefedett
karakterek számával osztjuk (`gaspar/evaluate.py`; karakterszinten ez a tokenenkénti loss-szal betűre egyezik).
Azonos: modell 6×6×384, kontextus 256 token, 5000 lépés, bfloat16, lépésenként 16 384 karakter.

| futás | param. | kar./token | val (pontos) | Δ | csúszó | **Δ csúszó** | rés | perc |
|---|---|---|---|---|---|---|---|---|
| bf16 (karakter) | 10,8 M | 1,00 | 1,0210 | | 0,9714 | | 0,132 | 7,4 |
| alpha | 10,8 M | 1,03 | 1,0178 | −0,003 | 0,9706 | **−0,001** | 0,126 | 7,2 |
| syl1024 | 11,5 M | 2,14 | 1,0192 | −0,002 | 0,9975 | **+0,026** | 0,210 | 3,8 |
| syl2048 | 12,3 M | 2,46 | 1,0245 | +0,004 | 1,0065 | **+0,035** | 0,251 | 3,5 |
| bpe512 | 11,1 M | 2,24 | 0,9899 | −0,031 | 0,9692 | **−0,002** | 0,190 | 3,7 |
| bpe1024 | 11,5 M | 2,67 | 0,9976 | −0,023 | 0,9802 | **+0,009** | 0,222 | 3,2 |
| bpe2048 | 12,3 M | 3,09 | 1,0147 | −0,006 | 0,9981 | **+0,027** | 0,291 | 2,9 |
| bpe1024_drop (p = 0,1) | 11,5 M | 2,67 | 1,0082 | −0,013 | 0,9912 | **+0,020** | 0,162 | 3,5 |

- **Melyik mérce?** A pontos (nem átfedő ablakos) kiértékelés szerint a BPE egyértelműen nyer (−0,03), a
  csúszóablakos szerint nem. A különbség ugyanaz a csapda, mint a 6. csoportban: egy 256 tokenes ablakban
  a BPE-modell átlagosan 128 × 2,67 ≈ 340 karakternyi előzményt lát, a karakterszintű csak 128-at. A pontos
  mérés tehát a hosszabb előzményt jutalmazza, nem a tokenizálást. A csúszóablakos mérésben mindenki
  (majdnem) teljes kontextust lát – ez a tisztességesebb összevetés, bár a BPE itt is több karaktert lát
  (≥ 224 token ≈ 600 karakter vs 224); a 6. csoport szerint ez legfeljebb ~0,01-et ér.
- **Várakozás és valóság** (bit/karakterben, a csúszóablakos Δ alapján; 1 nat = 1,44 bit):
  - *ábécé ±0,01* → **−0,001**: talált, a zajon belül. A kettős betű második jegye már karakterszinten is
    szinte biztos volt – egy tokenbe vonva semmit nem nyerünk.
  - *bpe512 −0,02 … +0,02* → **−0,003**: talált, gyakorlatilag azonos a karakterszinttel.
  - *bpe1024 0 … +0,03* → **+0,013**: talált.
  - *bpe2048 +0,02 … +0,06* → **+0,038**: talált.
  - *szótag 0 … 0,03-mal rosszabb a hasonló méretű BPE-nél* → 1024-nél **0,025**, 2048-nál **0,012** bittel
    rosszabb: talált. A kötött hangtani határok (*há-za-i-tok-ban*, *i-ga-zsá-got*) a modellnek nehezebbek,
    mint a BPE gyakoriság szerinti, sokszor morfémát követő egységei.
  - *BPE-dropout −0,01 … −0,02* → **+0,016**: nem talált. A dropout csökkenti a rést (0,222 → 0,162), de
    ennyi lépés alatt jobban fékez, mint amennyit a túltanulás ellen nyer – ugyanaz a kép, mint a 0,3-as
    dropoutnál a 3. csoportban: a val loss a végén még csökkent, a modell alultanult.
- **A nagyobb szótár többet magol:** a rés a szótárral nő (0,13 → 0,19 → 0,22 → 0,29). 3,5 M karakterből
  a 2048 tokenből sok ritka (48 token 10-nél kevesebbszer fordul elő), a modell ezekre túlillesztett
  becsléseket tanul. Kis adatnál a kis egység a biztonságosabb.
- **A gyakorlati nyereség a sebesség:** azonos szövegmennyiség 2–2,5-ször gyorsabban (bpe512: 3,7 perc vs
  7,4), csúszóablakosan azonos minőséggel. A generált szöveg a BPE-modellekből olvasásra összefüggőbbnek
  hat (hosszabb karakteres előzmény), de ez benyomás, nem mérés.
- **Egy elméleti fenntartás:** a BPE-modell egy adott bontás valószínűségét méri; a szövegnek más bontásai
  is lehetnének, ezek valószínűségét nem adja hozzá. A mért érték így a valódi, karakterenkénti loss felső
  becslése – a különbség jól tanult modellnél kicsi.
- **Lehetséges folytatás:** azonos *számítással* (nem azonos szövegmennyiséggel) a bpe512 kétszer annyi lépést
  kaphatna, mint a karakterszint; a 2. csoport (10 000 lépés: −0,022) alapján ez nyerhetne. A szótag
  „‹hosszú›” jelölős és LibreOffice-mintás változata a fenti eredmény után kevésbé ígéretes.

## Ötletek (a 8a előtt írva)

- **Négy tokenizáló összevetése ugyanazzal a modellel, bit/karakterben** – egyre nagyobb egységek:
  karakter → „ábécé-tokenizáló” (a magyar ábécé betűi) → szótag (hangtani egység) → BPE 512 / 1024 (statisztikai egység).
- **Ábécé-tokenizáló:** a magyar ábécé kettős betűi egy tokenként: `cs, dz, gy, ly, ny, sz, ty, zs`, valamint a
  forrás régies `cz`-je (*arcz*, *czím*); `dzs` nem kell (a szövegben 0-szor fordul elő). Mohó, balról jobbra bontás.
  - Előzetes számolás a tanítószövegen: a sorozat csak **3,1%-kal** rövidül (sz 40 015, gy 28 329, ny 12 293,
    ly 10 606, cs 9 312, zs 3 303, cz 2 209, ty 2 201, dz 28).
  - Várható hibák: morfémahatár (*igaz+ság* → hibás *zs*; az *igazság* három leggyakoribb alakja 242-szer),
    hosszú mássalhangzó (*asszony* → s + sz), nagybetűs változatok (*Sz*, *SZ*), ritka tokenek (*dz*).
  - Várakozás: ±0,01 bit/karakter körüli, a zaj határán lévő különbség (a második betű már most is „olcsó”).
- **Szótag-tokenizáló:** a magyar elválasztás szabályai szerint (minden magánhangzó egy szótag; mássalhangzó-
  torlódásból az utolsó kerül át; a kettős betűk egy egységek). Szótár: az 1024 / 2048 leggyakoribb szótag, a
  ritkább szótagok betűkre bomlanak.
  - Előzetes becslés (egyszerű szabályos bontás, kisbetűsítve): 4 673 féle szótag, átlag 2,45 betű, a sorozat a
    karakterszint ~53%-a; az 1024 leggyakoribb szótag a szótag-előfordulások 95%-át, a 2048 a 99%-át fedi le;
    a val szótagjainak csak 0,1%-a ismeretlen (a szavaknak 6,9%-a).
  - Az elválasztás hangtani, nem alaktani: *há-za-i-tok-ban* ↔ *ház-a-i-tok-ban*, a tő hol *ház*, hol *há*.
    Várakozás: a BPE szintje körül vagy kicsit alatta.
  - A szabályos bontás az összetételeknél és igekötőknél téved (*i-ga-zság*, *me-gér-té*). Lehetséges
    mini-kísérlet: szabályos bontás ↔ a LibreOffice magyar elválasztási mintái (összetétel-tudatos).
  - **Veszteségmentesség:** `decode(encode(szöveg)) == szöveg` a teljes korpuszon (próbával ellenőrizve).
  - **Hosszú kettős betűk – az 1908-as helyesírás sajátossága:**
    - Tövön belül rövidítve írja: *asszony, vissza, össze* (`ssz` 2 331-szer), *mennyei, annyira* (`nny` 693).
    - Toldalékhatáron kiírja mindkettőt (a mai helyesírás már rövidít): *királylyal, melylyel* (`lyly` 223),
      *gonoszszal, iszszák* (`szsz` 239), *aranynyal* (`nyny` 139), *arczczal* (`czcz` 42), *nagygyá* (`gygy` 35).
      A régi írásmód tehát jelöli a morfémahatárt, ez a szótagolásnak kedvez (*go-nosz-szal*).
    - Nem következetes: *mellyel* (17) mellett *melylyel*, *öccse* mellett *öcscse*.
    - Ezért az *asz-szony* típusú elválasztás nem lehet dekódolási szabály (ütközne a *gonosz-szal*-lal).
      Alapváltozat: az írott alakot követjük, *as-szony, vis-sza, mes-sze*. Változat: egy „hosszú” jelölő token
      (*a ‹hosszú› szony*), és összevetjük, melyiket tanulja jobban a modell.
- **A BPE első 30 összevonásának vizsgálata:** megtalálja-e magától az ábécé kettős betűit, és mit vesz fel még
  (toldalékok? gyakori szavak?).
- Saját BPE kis szótárral (512 / 1024 / 2048), összevetés a karakterszintű modellel **bit/karakterben**
  (a tokenenkénti loss nem hasonlítható közvetlenül).
- **Bővítés: BPE-dropout / subword regularization** (Kudo 2018, Provilkov és tsai 2020): tanítás közben
  véletlenszerűen kihagyott összevonások, így ugyanaz a szöveg többféle bontásban, keverten jut a modellhez.
  A kihagyási arány (p) néhány értékét kipróbáljuk. Kérdés: segít-e kis adatnál a túltanulás ellen?

---

← [7. fázis – Kísérletek](7-experiments.md) · [Fázisok](README.md) · [9. fázis – Böngészős változat](9-browser.md) →
