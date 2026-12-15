# Gaspar – záró összefoglaló

Karakterszintű GPT a nulláról, a revideált Károli-Biblia (1908) szövegén, Karpathy nanoGPT-je nyomán.
Tanulóprojekt: a cél az volt, hogy minden lépésnél értsük, mi történik és miért. A részletes döntések és
mérések a [fázisok](phases/README.md) leírásában, a futtatási parancsok a [parancsok](commands.md) között vannak;
ez a fájl a történet és a tanulságok.

## Számokban

| | |
|---|---|
| Tanítószöveg | 3,52 M karakter (1070 fejezet), validáció 0,41 M (119 véletlen fejezet) |
| Szótár | 90 karakter (az eredeti 80 + a versszámok 10 számjegye) |
| Legjobb modell | `steps10k`: 6 réteg × 6 fej × 384, 10,8 M paraméter, 10 000 lépés |
| Legjobb eredmény | val **0,999 nat = 1,44 bit/karakter**; csúszóablakosan **0,950 = 1,37 bit/karakter** |
| Tanítások | 30 futás, összesen kb. 6,2 óra GPU-idő (Apple M5 Max, MPS) |
| Kód | 16 számozott szkript (`scripts/`), közös csomag (`gaspar/`), böngészős változat (`web/`), kb. 5000 sor |

## Az út: a loss-létra

Minden fok egy-egy új ötlet, és mindegyiknek lemértük az árát és a hasznát (val loss, nat/karakter):

| Lépcső | Val loss | bit/kar. | Ami történt |
|---|---|---|---|
| Egyenletes találgatás | 4,500 | 6,49 | a kiindulópont: ln 90 |
| Unigram | 3,309 | 4,77 | betűgyakoriság |
| Bigram | 2,532 | 3,65 | egy betűnyi előzmény; a neurális bigram ugyanide jut |
| + figyelem (1 fej) | 2,363 | 3,41 | a modell már visszanéz |
| + 4 fej | 2,126 | 3,07 | ugyanannyi paraméter, csak más szerkezet |
| + feed-forward | 1,960 | 2,83 | a „gondolkodó” réteg |
| + 4 blokk, maradék nélkül | **3,309** | 4,77 | **elakad az unigram szintjén** |
| + reziduális kapcsolat | 1,429 | 2,06 | a legnagyobb ugrás |
| + LayerNorm | 1,286 | 1,86 | teljes GPT-blokk, 0,8 M paraméter |
| GPT 10M (dropout, lr-ütemezés, AdamW) | 1,021 | 1,47 | 10,8 M paraméter, 12 perc |
| 10 000 lépés | **0,999** | **1,44** | a legjobb |

## Amit megtanultunk

### Az architektúráról
- **A figyelem lényege egy súlyozott átlag**, ahol a súlyokat a modell maga számolja a q·k pontszámokból.
  Az ok-okozati maszk tiltja a jövőbe nézést, az 1/√d skálázás pedig megakadályozza, hogy a softmax
  egyetlen pozícióra „ugorjon”.
- **A figyelem önmagában vak a sorrendre**: az „És monda Isten” és a betűinek keveréke pozíció-beágyazás
  nélkül ugyanazt a kimenetet adja.
- **Maradék kapcsolat nélkül a mély háló nem tanítható.** Kezdéskor a jel szórása blokkonként kb. a századára
  zsugorodott (2,8·10⁻² → 10⁻⁹), és a modell pontosan az unigram loss-ánál (3,309) akadt meg. A kezdőértékek cseréje nem segített;
  az `x = x + blokk(x)` igen. Ez volt a projekt leglátványosabb pillanata.
- **A tanult fejek szakosodnak.** A böngészős figyelemtérképen mérve: az 1. réteg két feje 96–97%-ban az előző
  karakterre figyel, és három fej a súly kb. 80%-át az előző vers számára teszi, amikor az újat kell leírni.

### A tanításról és a mérésről
- **A mérés módja legalább annyit számít, mint a modell.** Kétszer is kiderült, hogy egy látszólagos javulás
  a mérésből jött: a hosszabb kontextusnál és a BPE-nél a nem átfedő ablakos kiértékelés a hosszabb előzményt
  jutalmazta, nem a jobb modellt. A csúszóablakos mérés (minden karakter ≥ 224 karakter előzményt lát) és a
  bit/karakter egység tette tisztességessé az összevetést.
- **A zajszintet mérni kell.** Három seed eltérése kb. 0,002; ennél kisebb különbségből nem szabad következtetni.
- **A túltanulásnak két arca van.** A train–val rés a hosszú előzménynél nyílik ki, és a modell a nem látott
  szövegen túl magabiztos (a val loss T ≈ 1,15-nél a legkisebb, nem 1-nél). Szó szerinti bemagolás viszont
  alig van: a generált szöveg kevesebbet egyezik a tanítószöveggel, mint egy valódi, nem látott bibliai fejezet.
- **A beállításokat nem lehet egyenként optimalizálni, aztán összerakni.** Külön-külön a 12 réteg, a 10 000 lépés,
  a GELU és a gyengébb dropout is javított; együtt túltanultak, és rosszabbak lettek bármelyiknél külön.
  A méretet, a tanítás hosszát és a regularizálást együtt kell hangolni.
- **A bfloat16 a Mac GPU-ján 1,64-szer gyorsabb**, azonos loss mellett. Ez volt a legnagyobb ingyen nyereség.

### A szövegről és a nyelvről
- **Miért ilyen alacsony a loss Shakespeare-hez képest?** Kb. azonos adatmennyiségnél a Bibliára 1,19, a
  Shakespeare-re 1,47 jön ki: kb. 0,28 nat a szöveg egységességéből (és a magyar helyesírás könnyen kitalálható
  második betűiből), kb. 0,17 nat a háromszoros adatból.
- **Az adat csökkenő hozamú**: 10% → 30% → 60% → 100% adat: 1,42 → 1,19 → 1,06 → 1,02.
- **Tokenizálás**, azonos modellel és szövegmennyiséggel, bit/karakterben mérve:
  - Az **ábécé-tokenizáló** (cs, sz, gy, ly, ny, ty, zs, cz, dz egy tokenként) nem hoz semmit: a kettős betű
    második jegye karakterszinten is szinte biztos volt.
  - A **BPE 512** ugyanolyan jó, mint a karakterszint, de 2-szer gyorsabban tanul. A nagyobb BPE-szótárak
    (1024, 2048) ennyi adatnál többet magolnak, és rosszabbak.
  - A **szótagolás** elmarad a hasonló méretű BPE-től: a hangtani határok (*há-za-i-tok-ban*) nehezebbek a
    modellnek, mint a gyakoriság szerinti, sokszor morfémát követő egységek (*ház|ait|ok|ban*, *igaz|ság*).
  - A **BPE magától újra felfedezi a magyar ábécét** (*sz* a 4., *gy* a 10. összevonás) és a gyakori toldalékokat,
    de a magánhangzó-harmónia párjait (*ban/ben*) egymástól függetlenül tanulja.
  - Az **1908-as helyesírás** toldalékhatáron kiírja a kettőzést (*királylyal, gonoszszal*), tövön belül nem
    (*asszony*) – ezért az *asz-szony* típusú elválasztás nem lehetett dekódolási szabály.

## Várakozás és valóság

A kísérletek előtt minden alkalommal leírtuk, mit várunk. A mérleg:

| Eltaláltuk | Tévedtünk |
|---|---|
| A frac30 (≈ tiny Shakespeare méret) loss-a (1,15–1,25 → 1,193) | A kis modell rosszabb lett a vártnál (alultanult, nem az adat korlátozta) |
| A GELU kicsi nyeresége, a súlymegosztás hatástalansága | Az 512-es kontextus semmit nem hozott (vártunk legfeljebb −0,01-et) |
| Az ábécé-, a BPE- és a szótag-tokenizáló sorrendje és nagyságrendje | A bfloat16 gyorsulását (semmit vártunk, 1,64× lett) |
| Az előző karakter és a versszám figyelőfejei | A „legjobb recept” (összeadódó hatások helyett kioltották egymást) |
| | A BPE-dropout (segítség helyett alultanulás) |
| | A GPU generáláskor is gyorsabb, a „szókezdet-fej” nem jelent meg a nagy modellben |

A tévedések tanítottak a legtöbbet.

## Amit a modell tud – és amit nem

> **Mert úgy szerette Isten** a királyt, a mint az egész Izráelen Kármelből kell semmit sem rendelte.
> 26 Nemcsak a tanácsosok közt felmennek, hanem mindenek, a kik eljőnek vala a király…

- **Tudja:** a régies igealakokat (*elküldé, cselekedett vala, eljőnek vala*), a bibliai mondatritmust,
  a neveket, a versszámok sorrendjét, a fejezetcímek formáját (50-ből 49 létező könyvnévvel).
- **Nem tudja:** a tartalmat. Ábrahám elküldi Mózest, kitalált könyvek születnek
  (*„János apostol első levele a filippibeliekhez”*). Stílust tanult, nem jelentést – ahogy a projekt
  elején vártuk.

## Kipróbálás

A `steps10k` a legjobb modell; a [gyors kezdés](../README.md#gyors-kezdés) után a
`uv run scripts/12_experiments.py --groups 2` tanítja be (Apple M5 Max-on kb. 25 perc), utána:

```bash
uv run scripts/10_generate.py --name steps10k --prompt 'És monda Isten:' --temperature 0.8
```

```bash
uv run scripts/15_export_web.py --name steps10k
npm --prefix web run dev
```

Az utóbbi a böngészős változatot indítja (http://localhost:5173): saját, könyvtár nélküli TypeScript-számítás
KV-cache-sel (kb. 50–65 token/s), csúszkákkal, a „Mit lát a modell?” panellel és az élő figyelemtérképpel.
A TS-modell logitjai 10⁻⁵-en, a figyelemsúlyai 7·10⁻⁷-en belül egyeznek a PyTorch-éval.

## Nyitott kérdések, ha egyszer folytatnánk

- **GELU vagy bfloat16?** A 21 M-es recept romlását valószínűleg a GELU okozta, de egy „12 réteg + bfloat16,
  ReLU” futás döntené el (kb. 15 perc).
- **BPE azonos számítással:** a bpe512 lépésenként fele annyi ideig fut, így ugyanannyi idő alatt kétszer annyi
  lépést kaphatna – a 10 000 lépéses karakterszintű futás alapján ez nyerhetne.
- **Több adat:** a modell az adat határán jár. Egy hasonló korú és helyesírású magyar szöveg hozzáadása mutatná meg, mennyit ér még a több szöveg.
- **WebGPU:** a böngészős változat a grafikus kártyán is futhatna.
