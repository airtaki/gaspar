# 9. fázis – Böngészős változat

**Feladat:** generálás TypeScriptben, böngészőben: saját forward, KV-cache, felület. **Szkriptek:** `15_export_web.py`, `web/`.

## 9a – Export és a modell számítása TypeScriptben

(felület még nincs). A modell előre-számítását
könyvtár nélkül, egyszerű ciklusokkal írtuk meg (`web/src/ops.ts`: lineáris réteg, LayerNorm, softmax,
ReLU/GELU; `web/src/model.ts`: beágyazás, többfejes oksági figyelem, feed-forward, maradék kapcsolat),
és a karakter- és a BPE-tokenizálót is (`web/src/tokenizer.ts`). Az exportot a
`scripts/15_export_web.py` készíti (`web/public/models/<név>/`: `manifest.json`, `weights.bin` float32-ben,
valamint próbaadatok). A tesztek Node beépített tesztfuttatójával, fordítás nélkül futnak (`cd web && npm test`).

| ellenőrzés | steps10k (karakter) | bpe512 |
|---|---|---|
| logitok 64 tokenre: legnagyobb eltérés a PyTorch-tól | 1,1·10⁻⁵ | 1,2·10⁻⁵ |
| azonos legvalószínűbb token | 64/64 | 64/64 |
| mohó generálás (60 token) | azonos | azonos |
| tokenizálás a teljes val-szövegen (Python val.bin-nel) | azonos (6 ms) | azonos (62 ms) |
| sebesség KV-cache nélkül | 3,6 token/s | 4,7 token/s |

- Az eltérés (10⁻⁵) a kerekítésből jön: a JS a szorzatösszegeket 64 bites számként gyűjti, a PyTorch
  32 bitesként. A logitok nagysága ~19, tehát a relatív eltérés ~10⁻⁶ – a modell ugyanaz.
- A mohó (T = 0) generálás a BPE-modellnél ismétlésbe fut (*„és a te beszédedet megtartod, és a te
  beszédedet megtartod…”*) – ez a mohó dekódolás ismert hibája, ezért kell a mintavétel (6. fázis).
- Sebesség: egy 64 tokenes előre-számítás ~0,4 s (≈ 3,4 GFLOP/s egy szálon). KV-cache nélkül minden új
  tokennél az egész eddigi szöveget újraszámoljuk – ezt javítja a 9b.

## 9b – KV-cache, mintavétel, böngészős felület

(`npm --prefix web run dev` → http://localhost:5173).
- **KV-cache** (`web/src/model.ts`, `forwardCached`): a korábbi tokenek kulcs- és értékvektorai (K, V)
  nem változnak, ezért rétegenként eltároljuk őket, és új tokennél csak egyetlen sort számolunk végig.
  A logitok bitre azonosak a gyorsítótár nélküli számításéval; a sebesség Node-ban **3,6–4,7 → 129–146
  token/s** (~35×), a böngészőben ~65 token/s (a rajzolással együtt).
- **A 256-os ablakon túl** (`web/src/generate.ts`): a pozíció-beágyazás miatt az ablak csúszásakor minden
  tárolt K, V érvényét veszti. A Python minden tokennél elölről számolja az utolsó 256-ot (pontos, lassú);
  itt betelt ablaknál csak az utolsó 128 tokent tartjuk meg, és arra építjük újra a gyorsítótárat. A modell
  így 128–256 tokennyi előzményt lát – a 7. fázis szerint 128 után az előzmény már alig javít.
- **Mintavétel** (`web/src/sampling.ts`): temperature → top-k → top-p, ugyanúgy, mint a Pythonban, és
  egy seedelhető véletlenszám-generátor (mulberry32). A húzások a PyTorch-éval nem egyeznek (más generátor),
  ezért az egyezést T = 0-nál ellenőrizzük.
- **Felület** (`web/index.html`, `web/src/main.ts`): modellválasztó (`web/public/models/index.json`),
  kezdőszöveg, csúszkák (temperature, top-k, top-p, hossz), seed, folyó szöveg mód (a `--plain` megfelelője),
  tokenhatárok színezése (BPE-nél látszik, mekkora egységekben ír a modell), és a „Mit lát a modell?”
  panel: lépésenként a 10 legvalószínűbb jelölt (T = 1-nél és a húzáskor), a bizonytalanság bitben és a
  kihúzott token. A számolás a fő szálon fut, minden token után visszaadva a vezérlést a böngészőnek.
- **Tesztek:** 13 teszt (`cd web && npm test`): logitok, mohó generálás gyorsítótárral és anélkül,
  600 token a 256-os ablakon túl, tokenizálás, mintavétel. Típusellenőrzés: `npm --prefix web run typecheck`.

## 9c – Élő figyelemtérkép

(a felület „Hová figyel a modell?” panelje).
- **A súlyok:** a TS-figyelem softmax utáni súlyait egy választható `record` tömb rögzíti az utolsó tokenre,
  mind a 36 fejre. Ellenőrzés: az export a kézzel írt PyTorch-figyelemmel (a beépített `sdpa` nem adja vissza
  a súlyokat) kiírja a próbaszöveg utolsó pozíciójának súlyait (`test_attention.bin`); a TS-é legfeljebb
  **6,6·10⁻⁷**-nel tér el, a sorösszegek 1-től 3·10⁻⁸-nal.
- **A panel:** 6 × 6-os rács (réteg × fej), cellánként az utolsó 48 pozíció súlya csíkként, alatta az átlagos
  figyelési távolság (↶); kattintásra a kiválasztott fej (vagy a réteg átlaga) színezi a szöveget; generálás
  után egy token fölé víve visszanézhető, hová figyeltek a fejek annál a lépésnél. A szín a súly négyzetgyöke
  (hogy a kis súlyok is látsszanak), egyetlen árnyalat, világos és sötét módban külön hangolva.
  Sebesség: ~65 → ~52 token/s (a tárolás és a rajzolás ára).
- **Fejek szerepe, mérve** (`npm --prefix web run heads`: steps10k, a validációs szöveg első 6000 karaktere,
  teacher forcing; az érték az adott pozíció(k)ra jutó átlagos súly):

  | szerep | legerősebb fejek | 36 fej átlaga | várakozásom |
  |---|---|---|---|
  | előző karakter | 1. réteg 6. fej **0,97**, 1. réteg 3. fej **0,96**, 2. réteg 1. fej 0,72 | 0,16 | talált |
  | előző versszám (sortörés után, a következő versszám előtt; 44 eset) | 3. réteg 3. fej **0,81**, 3. réteg 5. fej **0,80**, 2. réteg 3. fej **0,79** | 0,17 | talált |
  | a szó első betűje (a szó ≥ 3. betűjénél) | 1. réteg 2. fej 0,25 | 0,06 | **nem talált** |

  - **Az 1. réteg két feje tiszta „előző karakter” fej** (97%, 96%): ezzel jut el az információ a szomszédos
    betűkről – a bigram tudása beépítve a hálóba.
  - **A versszámot a modell tényleg „kiolvassa”:** amikor sortörés után az új vers számát kell leírnia, a 2–3.
    réteg három feje a súly ~80%-át az előző vers számjegyeire teszi (a véletlen kb. 1–2% lenne). A felületen
    ez szépen látszik: a *3* írásakor a 3. réteg 3. feje szinte csak az előző *2*-esre néz.
  - **„Szókezdet-fej” ebben a modellben nincs** (a 4b 6. lépcsőjében volt): a szó első betűjére jutó súly
    legfeljebb 0,25. A szóhatár információja máshogy, valószínűleg több fej együttesében jelenik meg.
  - **Az átlagos távolság rétegenként** 4,8 · 64,7 · 12,5 · 18,1 · 26,5 · 55,5 pozíció: az 1. réteg közelre néz,
    a 2. és a 6. réteg messzire – nem igaz, hogy „minél mélyebb, annál messzebb”.

---

← [8. fázis – Tokenizálók](8-tokenizers.md) · [Fázisok](README.md)
