"""Check a ticker universe file before it is used (no store writes).

Every ticker gets PASS, WARN, or FAIL with reasons:

- FAIL no_cik, foreign_filer, multi_class (SEC EDGAR); no_annual_report when the
  CIK has filed no annual report at all (not foreign, but no 10-K history to use)
- FAIL too_new, stale (daily prices)
- FAIL sector (missing sector / sector_etf, or the ETF has no prices)
- WARN small_sector, ambiguous_ticker

A request that fails outright is reported as FAIL edgar_error / price_error: the
ticker could not be verified, so it is not kept.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import yaml

from stockforecast.ingest.edgar import ticker_map
from stockforecast.ingest.prices import _fetch_with_retries

ANNUAL_FORMS = ("10-K", "10-KT", "20-F", "40-F")
SHARE_FORMS = {"10-K", "10-Q"}
STALE_DAYS = 7
MAX_SUBMISSION_PAGES = 5

# Ordinary English words that are (or could be) tickers. Headlines use them in
# their ordinary meaning, so news relevance matching is unreliable for them.
COMMON_WORDS = frozenset(
    """
    ACT ADD AGE AID AIM AIR ALL AND ANY APE APP ARE ARM ART ASK BAD BAG BAN BAR BAT BED
    BEE BET BIG BIT BOX BOY BUD BUG BUS BUT BUY CAB CAN CAP CAR CAT COP COW CRY CUP CUT
    DAD DAY DIG DOG DOT DRY DUE EAR EAT EGG END ERA EYE FAN FAR FAT FEW FIG FIT FIX FLY
    FOR FOX FUN FUR GAP GAS GET GOT GUN GUT GUY HAS HAT HER HIM HIS HIT HOT HOW HUB HUG
    ICE ILL INK INN ITS JAM JAR JET JOB JOY KEY KID KIT LAB LAP LAW LAY LED LEG LET LID
    LIE LIP LOG LOT LOW MAD MAN MAP MAT MAY MIX MOB MOM MUD NET NEW NIL NOT NOW NUT OAK
    ODD OFF OIL OLD ONE OUR OUT OWL OWN PAD PAN PAY PEA PEN PEP PET PIE PIG PIN PIT POP
    POT PRO PUT RAG RAM RAN RAT RAW RAY RED RIB RID RIG RIM RIP ROB ROD ROW RUB RUG RUN
    SAD SAW SAY SEA SEE SET SEW SHE SHY SIN SIP SIT SIX SKI SKY SON SPA SPY SUN TAB TAG
    TAN TAP TAR TAX TEA TEN THE TIE TIN TIP TOE TON TOO TOP TOY TRY TUB TWO USE VAN VET
    VIA WAR WAS WAY WEB WET WHO WHY WIN WIT YES YET YOU ZIP ZOO
    ABLE ACRE AREA ARMY AWAY BABY BACK BAKE BALL BAND BANK BARK BASE BATH BEAM BEAN BEAR
    BEAT BEEF BELL BELT BEND BEST BIKE BILL BIRD BITE BLUE BOAT BODY BOLD BOLT BOND BONE
    BOOK BOOM BOOT BORN BOSS BOTH BOWL BULL BURN BUSY CAKE CALL CALM CAME CAMP CARD CARE
    CARS CART CASE CASH CAST CELL CHAT CHIP CITY CLAY CLUB COAL COAT CODE COIN COLD COME
    COOK COOL COPE COPY CORE CORN COST CREW CROP CUBE CURE DARK DATA DATE DAWN DEAL DEAR
    DEBT DECK DEEP DEER DESK DIAL DIET DISH DOCK DOOR DORM DOSE DOWN DRAW DROP DRUG DRUM
    DUAL DUCK DUST DUTY EACH EARN EASE EAST EASY ECHO EDGE ELSE EPIC EVEN EVER EXIT FACE
    FACT FAIL FAIR FALL FAME FARM FAST FATE FEAR FEED FEEL FILE FILL FILM FIND FINE FIRE
    FIRM FISH FIVE FLAG FLAT FLEX FLOW FOAM FOLD FOLK FOOD FOOT FORD FORM FORT FOUR FREE
    FROG FUEL FULL FUND GAIN GAME GATE GEAR GIFT GIRL GIVE GLAD GLOW GLUE GOAL GOLD GOLF
    GOOD GRAB GRAY GREW GRID GRIP GROW GULF HAIR HALF HALL HAND HANG HARD HARM HAWK HEAD
    HEAL HEAR HEAT HELD HELP HERB HERE HERO HIDE HIGH HIKE HILL HINT HIRE HOLD HOLE HOME
    HOOD HOOK HOPE HORN HOST HOUR HUGE HUNT HURT IDEA INTO IRON ITEM JAZZ JOIN JUMP JUST
    KEEN KEEP KICK KIND KING KITE KNEE KNOW LACE LACK LADY LAKE LAMB LAMP LAND LANE LAST
    LATE LAWN LEAD LEAF LEAN LEFT LEND LENS LESS LIFE LIFT LIKE LIME LINE LINK LION LIST
    LIVE LOAD LOAN LOCK LOFT LONG LOOK LOOP LORD LOSE LOSS LOST LOUD LOVE LUCK MADE MAIL
    MAIN MAKE MALL MANY MARK MASK MASS MATE MEAL MEAN MEAT MEET MELT MENU MESH MILD MILE
    MILK MILL MIND MINE MINT MISS MODE MOLD MOOD MOON MORE MOST MOVE MUCH MUST NAIL NAME
    NAVY NEAR NEAT NECK NEED NEST NEWS NEXT NICE NINE NODE NONE NOON NOSE NOTE OPEN OVAL
    OVEN OVER PACE PACK PAGE PAID PAIN PAIR PALM PARK PART PASS PAST PATH PEAK PEAR PICK
    PIER PILE PINE PINK PIPE PLAN PLAY PLOT PLUG PLUS POEM POET POLE POLL POND POOL POOR
    PORT POSE POST POUR PRAY PULL PUMP PURE PUSH RACE RACK RAIL RAIN RANK RARE RATE READ
    REAL REAR RELY RENT REST RICE RICH RIDE RING RISE RISK ROAD ROCK ROLE ROLL ROOF ROOM
    ROOT ROPE ROSE RULE RUSH SAFE SAID SAIL SALE SALT SAME SAND SAVE SEAL SEAT SEED SEEK
    SEEM SELF SELL SEND SHIP SHOE SHOO SHOP SHOT SHOW SHUT SICK SIDE SIGN SILK SING SINK
    SITE SIZE SKIN SLIM SLOW SNAP SNOW SOAP SOFA SOFT SOIL SOLD SOLE SOME SONG SOON SORT
    SOUL SOUP SPIN SPOT STAR STAY STEM STEP STOP SUCH SUIT SURE SWIM TAIL TAKE TALE TALK
    TALL TANK TAPE TASK TEAM TELL TEND TENT TERM TEST TEXT THAN THAT THEM THEN THEY THIN
    THIS TIDE TIDY TIER TILE TIME TINY TIRE TOLD TOLL TONE TOOK TOOL TOUR TOWN TRAP TRAY
    TREE TRIP TRUE TUBE TUNE TURN TWIN TYPE UNIT UPON USED USER VAST VERY VIEW VOTE WAGE
    WAIT WAKE WALK WALL WANT WARM WARN WASH WAVE WEAK WEAR WEEK WELL WENT WEST WHAT WHEN
    WIDE WIFE WILD WILL WIND WINE WING WIRE WISE WISH WITH WOLF WOOD WOOL WORD WORE WORK
    WRAP YARD YEAR YELP YOGA ZERO ZONE
    ALIGN ALLY BEACH BOOST BRAND BRAVE BREAD BRICK BRIGHT CABLE CHAIR CHEF CLEAN CLEAR
    CLICK CLOCK CLOUD COACH CRAFT CROWN DAILY DREAM DRIVE EARTH ENTER FIELD FLASH FLEET
    FRESH FRONT FRUIT GLASS GLOBE GRACE GRAIN GRAND GREEN GROUP GUARD GUIDE HAPPY HEART
    HONEY HORSE HOUSE IMAGE JUICE LEVEL LIGHT LUCKY MAGIC MONEY MOVIE MUSIC NORTH OCEAN
    PEACE PIANO PILOT PLANE PLANT POINT POWER PRIME PROOF QUEST QUICK RADIO REACH ROYAL
    SCALE SCORE SHARE SHELL SHIFT SHINE SKILL SMART SMILE SOLAR SOUND SOUTH SPACE SPARK
    SPEED SPORT STACK STAGE STEEL STONE STORE STORM STYLE SUGAR SWEET TABLE TEACH TIGER
    TODAY TOTAL TOUCH TRACK TRADE TRAIN TREND TRUCK TRUST UNITY VALUE VITAL VOICE WATCH
    WATER WHEEL WHITE WORLD YIELD YOUNG
    """.split()
)


@dataclass
class UniverseEntry:
    """One raw entry of a tickers file (validated leniently: blanks are kept)."""

    ticker: str
    sector: str
    sector_etf: str
    raw: dict[str, Any] = field(default_factory=dict)
    ciks: list[str] = field(default_factory=list)


@dataclass
class TickerCheck:
    """Outcome for one ticker."""

    ticker: str
    sector: str
    sector_etf: str
    fails: list[str] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.fails:
            return "FAIL"
        return "WARN" if self.warns else "PASS"

    @property
    def reason(self) -> str:
        parts = [*self.fails, *self.warns, *self.notes]
        return "; ".join(parts) if parts else "ok"


@dataclass
class PriceSpan:
    """First and last daily price date returned for a symbol (None = no rows)."""

    first: date | None
    last: date | None
    error: str | None = None


def load_universe(path: Path | str) -> list[UniverseEntry]:
    """Read a tickers YAML file; missing sector fields become empty strings."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of ticker entries")
    entries: list[UniverseEntry] = []
    for item in data:
        if not isinstance(item, dict) or not str(item.get("ticker") or "").strip():
            raise ValueError(f"{path}: every entry needs a ticker, got {item!r}")
        entries.append(
            UniverseEntry(
                ticker=str(item["ticker"]).strip().upper(),
                sector=str(item.get("sector") or "").strip(),
                sector_etf=str(item.get("sector_etf") or "").strip().upper(),
                raw=item,
                ciks=[str(cik).strip().zfill(10) for cik in item.get("ciks") or []],
            )
        )
    return entries


def is_ambiguous_ticker(ticker: str) -> bool:
    """One or two letters, or an ordinary English word."""
    symbol = ticker.strip().upper()
    return len(symbol) <= 2 or symbol in COMMON_WORDS


def latest_annual_form(submissions: Any, client: Any) -> str | None:
    """Form type of the newest annual report (10-K / 10-KT / 20-F / 40-F, amendments ignored)."""
    if not isinstance(submissions, dict) or not isinstance(submissions.get("filings"), dict):
        raise ValueError("SEC submissions response has no filings object")
    filings = submissions["filings"]

    def newest(block: Any) -> str | None:
        if not isinstance(block, dict):
            return None
        forms = block.get("form") or []
        dates = block.get("filingDate") or []
        found = [
            (str(filed), str(form))
            for form, filed in zip(forms, dates)
            if str(form) in ANNUAL_FORMS
        ]
        return max(found)[1] if found else None

    form = newest(filings.get("recent"))
    if form is not None:
        return form
    pages = [
        page for page in filings.get("files") or [] if isinstance(page, dict) and page.get("name")
    ]
    pages.sort(key=lambda page: str(page.get("filingTo", "")), reverse=True)
    for page in pages[:MAX_SUBMISSION_PAGES]:
        form = newest(client.get_submissions_file(str(page["name"])))
        if form is not None:
            return form
    return None


def _first_cik_with_annual_report(
    candidates: list[str], client: Any
) -> tuple[str, str | None, str | None]:
    """(cik, newest annual form, error) for the first candidate that has an annual report.

    With none, returns the first candidate and form None. A request error stops the
    search (the ticker cannot be verified).
    """
    for cik in candidates:
        try:
            form = latest_annual_form(client.get_submissions(cik), client)
        except Exception as error:
            return cik, None, f"CIK {cik}: {type(error).__name__}: {error}"
        if form is not None:
            return cik, form, None
    return candidates[0], None, None


def share_class_count(concept: Any) -> tuple[int, str | None]:
    """Largest number of dei:EntityCommonStockSharesOutstanding values sharing one
    accession and date in the newest 10-K/10-Q, and that accession."""
    if not isinstance(concept, dict):
        return 0, None
    rows = [
        row
        for unit_rows in (concept.get("units") or {}).values()
        if isinstance(unit_rows, list)
        for row in unit_rows
        if isinstance(row, dict) and row.get("form") in SHARE_FORMS and row.get("accn")
    ]
    if not rows:
        return 0, None
    latest = max(rows, key=lambda row: (str(row.get("filed", "")), str(row["accn"])))
    accession = str(latest["accn"])
    counts = Counter(str(row.get("end")) for row in rows if str(row["accn"]) == accession)
    return max(counts.values()), accession


def _price_span(
    client: Any, symbol: str, start: date, end: date, sleep: Callable[[float], None]
) -> PriceSpan:
    try:
        frame, _ = _fetch_with_retries(client, symbol, start, end, sleep)
    except Exception as error:  # reported, never silently dropped
        return PriceSpan(None, None, f"{type(error).__name__}: {error}")
    if frame is None or frame.empty:
        return PriceSpan(None, None)
    closes = frame.dropna(subset=["close"]) if "close" in frame else frame
    if closes.empty:
        return PriceSpan(None, None)
    days = sorted(closes["event_time"])
    return PriceSpan(days[0], days[-1])


def check_universe(
    entries: list[UniverseEntry],
    *,
    edgar_client: Any,
    price_client: Any,
    data_dir: Path | str,
    today: date,
    first_grid_date: date,
    price_buffer_days: int,
    min_sector_size: int,
    progress: Callable[[str, int], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    symbol_delay_seconds: float = 0.0,
) -> list[TickerCheck]:
    """Run every rule. Network goes only through the two injected clients."""
    price_start = first_grid_date - timedelta(days=price_buffer_days)
    results: list[TickerCheck] = []
    etf_spans: dict[str, PriceSpan] = {}
    ciks: dict[str, str] | None = None
    ticker_map_error: str | None = None
    try:
        ciks = ticker_map(data_dir, edgar_client)
    except Exception as error:
        ticker_map_error = f"edgar_error: SEC ticker map ({type(error).__name__}: {error})"

    for entry in entries:
        check = TickerCheck(entry.ticker, entry.sector, entry.sector_etf)
        results.append(check)

        # SEC EDGAR rules
        if entry.ciks:
            candidates = list(entry.ciks)
            mapped = (ciks or {}).get(entry.ticker)
            if mapped is not None and mapped != candidates[0]:
                check.notes.append(
                    f"note: SEC map CIK {mapped} differs from first listed CIK {candidates[0]}"
                )
        elif ticker_map_error is not None:
            candidates = []
            check.fails.append(ticker_map_error)
        elif entry.ticker not in (ciks or {}):
            candidates = []
            check.fails.append("no_cik: ticker not found in the SEC ticker map")
        else:
            candidates = [ciks[entry.ticker]]
        if candidates:
            cik, form, error_text = _first_cik_with_annual_report(candidates, edgar_client)
            if error_text is not None:
                check.fails.append(f"edgar_error: submissions ({error_text})")
            elif form is None:
                listed = ", ".join(candidates)
                check.fails.append(
                    f"no_annual_report: CIK {listed} has no 10-K/20-F/40-F yet "
                    "(new registrant, e.g. a holding-company reorganization; "
                    "older filings sit under the predecessor CIK: list it under ciks)"
                )
            elif form not in ("10-K", "10-KT"):
                check.fails.append(f"foreign_filer: latest annual report is a {form}")
            if entry.ciks and form is not None:
                check.notes.append(
                    f"cik_used: {cik} (first of {', '.join(candidates)} with a {form})"
                )
            try:
                concept = edgar_client.get_company_concept(
                    cik, "dei", "EntityCommonStockSharesOutstanding"
                )
                count, accession = share_class_count(concept)
                if count > 1:
                    check.fails.append(
                        f"multi_class: {count} share counts in {accession} "
                        "(dei:EntityCommonStockSharesOutstanding)"
                    )
                elif count == 0:
                    check.notes.append("note: no dei share count in 10-K/10-Q")
            except Exception as error:
                check.fails.append(
                    f"edgar_error: share count ({type(error).__name__}: {error})"
                )

        # Price rules
        span = _price_span(price_client, entry.ticker, price_start, today, sleep)
        if span.error is not None:
            check.fails.append(f"price_error: {span.error}")
        elif span.first is None:
            check.fails.append(f"stale: no daily prices since {price_start}")
        else:
            if span.first > first_grid_date:
                check.fails.append(
                    f"too_new: first price {span.first} is after first grid week "
                    f"{first_grid_date}"
                )
            age = (today - span.last).days
            if age > STALE_DAYS:
                check.fails.append(f"stale: last price {span.last} is {age} days old")

        # Sector rules
        if not entry.sector or not entry.sector_etf:
            missing = [name for name in ("sector", "sector_etf") if not getattr(entry, name)]
            check.fails.append(f"sector: {' and '.join(missing)} missing")
        else:
            if entry.sector_etf not in etf_spans:
                etf_spans[entry.sector_etf] = _price_span(
                    price_client, entry.sector_etf, price_start, today, sleep
                )
            etf = etf_spans[entry.sector_etf]
            if etf.error is not None or etf.first is None:
                detail = f" ({etf.error})" if etf.error else ""
                check.fails.append(f"sector: sector ETF {entry.sector_etf} has no prices{detail}")

        if is_ambiguous_ticker(entry.ticker):
            check.warns.append("ambiguous_ticker: one or two letters or an English word")
        if progress is not None:
            progress(entry.ticker, len(check.fails))
        if symbol_delay_seconds:
            sleep(symbol_delay_seconds)

    passing = Counter(check.sector for check in results if check.status != "FAIL")
    for check in results:
        if check.status != "FAIL" and passing[check.sector] < min_sector_size:
            check.warns.insert(
                0,
                f"small_sector: {passing[check.sector]} passing in {check.sector} "
                f"(< xs.min_sector_size={min_sector_size})",
            )
    return results


def sector_totals(results: list[TickerCheck]) -> list[dict[str, Any]]:
    """Per-sector counts in first-seen order."""
    rows: dict[str, dict[str, Any]] = {}
    for check in results:
        row = rows.setdefault(
            check.sector or "(missing)",
            {"sector": check.sector or "(missing)", "PASS": 0, "WARN": 0, "FAIL": 0},
        )
        row[check.status] += 1
    return list(rows.values())


_ENTRY_START = re.compile(r"^-\s")


def _split_entries(text: str) -> list[tuple[str, list[str]]]:
    """Split YAML text into ("entry", lines) and ("other", [line]) chunks."""
    chunks: list[tuple[str, list[str]]] = []
    for line in text.splitlines(keepends=True):
        if _ENTRY_START.match(line):
            chunks.append(("entry", [line]))
        elif chunks and chunks[-1][0] == "entry" and line[:1] in (" ", "\t") and line.strip():
            chunks[-1][1].append(line)
        else:
            chunks.append(("other", [line]))
    return chunks


def checked_file_text(
    source_text: str,
    results: list[TickerCheck],
    check_date: date,
    source_name: str,
) -> str:
    """Copy of the tickers file keeping PASS/WARN entries (with their comments)."""
    status = {check.ticker: check for check in results}
    removed = [check for check in results if check.status == "FAIL"]
    removed_text = (
        "; ".join(f"{check.ticker} ({'; '.join(check.fails)})" for check in removed)
        if removed
        else "none"
    )
    header = (
        f"# universe check {check_date.isoformat()} of {source_name}: kept "
        f"{len(results) - len(removed)}, removed {len(removed)}: {removed_text}\n"
    )
    output = [header]
    for kind, lines in _split_entries(source_text):
        if kind == "entry":
            parsed = yaml.safe_load("".join(lines))
            ticker = (
                str(parsed[0].get("ticker", "")).strip().upper()
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict)
                else ""
            )
            check = status.get(ticker)
            if check is not None and check.status == "FAIL":
                continue
        output.extend(lines)
    return "".join(output)
