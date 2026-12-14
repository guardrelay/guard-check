"""Layer 3 — Generation Capabilities, Prompt Caching (>= 4,200 neutral tokens), Tools, Structured JSON,
Dynamic In-RAM PNG Vision (`VRF-XXXX` + colored shape), Anti-Cache Logic, and Optional Long Context (3 needles).
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import secrets
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from guard_check.engine.layer2_tokenizer import _extract_input_tokens, make_neutral_base
from guard_check.models.catalog import ModelProfile
from guard_check.models.schemas import DetectorResult
from guard_check.protocols.client import UniversalAPIClient


def _load_vision_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


_CACHE_PARAGRAPHS_PRIMARY: tuple[str, ...] = (
    "Northern maritime lighthouses built in the nineteenth century combined interlocking granite ashlar masonry with cast-iron lantern galleries and rotating catadioptric Fresnel glass arrays that focused oil-lamp beams across thirty nautical miles.",
    "Botanical surveys across alpine meadows record distinct elevation belts where cushion sedges, dwarf arctic willows, and mossy saxifrages complete their flowering cycle within six frost-free summer weeks on shallow limestone soils.",
    "Coastal hydrographers compiled annual harbor tide tables by correlating lunar perigee transits with long-term barometric logs using brass gear-driven harmonic tide-predicting machines housed in port observatories.",
    "Traditional stoneware glazing balances silica glass formers, kaolin alumina stabilizers, and wood-ash calcium fluxes to produce durable matte and celadon finishes across wood-fired hillside climbing chambers.",
    "Temperate river basin monitoring stations archive daily diurnal air temperature range, Class-A evaporation pan losses, groundwater piezometer depths, and late-winter snowpack water equivalent measurements.",
    "Mechanical chronometry relies on bimetallic balance wheels, synthetic ruby pallet stones, and temperature-stable nickel-alloy hairsprings so marine timekeepers maintain sub-second daily rate consistency across ocean voyages.",
    "Classical architectural acoustics tunes concert hall reverberation times around two seconds by pairing heavy plaster diffusing coffers with suspended timber canopy panels and upholstered audience seating.",
    "Cartographers transitioning from copperplate engraving to photolithography standardized contour intervals, hachure shading, and trigonometric triangulation benchmarks across national topographic map series.",
    "Movable metal typography balanced lead, tin, and antimony ratios in punch-cut matrices so typefounders could cast crisp serif letterforms capable of surviving hundreds of thousands of letterpress impressions.",
    "Handloom damask weaving uses weighted harness shafts and punched pattern cards to alternate warp-faced satin figures against weft-faced ground cloth using long-staple flax linen yarns.",
    "Stratigraphic geologists correlate sedimentary basins by comparing index fossil assemblages, volcanic ash marker beds, and paleomagnetic polarity reversals preserved inside deep drill cores.",
    "Physical oceanographers trace abyssal thermohaline circulation by deploying autonomous profiling floats that measure salinity, potential temperature, and dissolved oxygen down to two thousand meters.",
    "Western baroque counterpoint treats independent melodic voices according to strict consonant intervals, prepared suspensions, and voice-leading rules that avoid parallel fifths and octaves.",
    "Historical linguists reconstruct proto-language sound shifts by comparing systematic cognate correspondences in kinship nouns, numerals, and body-part vocabularies across geographically separated dialects.",
    "Dryland terrace farming in Mediterranean hillsides conserves seasonal rainfall through stone retaining walls, mulched olive groves, and drought-tolerant durum wheat varieties rotated with field legumes.",
    "Glaciologists estimate regional ice-sheet mass balance by combining airborne laser altimetry profiles with stake-network ablation readings collected along outlet glacier centerlines.",
    "Aeronautical pioneers refined cambered airfoil sections inside early open-return wind tunnels by measuring lift-to-drag polars on varnished spruce wing models suspended from mechanical balances.",
    "Arch stone bridges distribute vertical deck loads into lateral thrust through radial voussoir blocks locked by a central keystone and anchored into solid bedrock abutments on opposite riverbanks.",
    "Mountain railway engineers overcame steep alpine gradients with spiral rock tunnels, rack-and-pinion center rails, and masonry viaducts sized to clear spring snowmelt floods.",
    "Research libraries preserve fragile rag-paper manuscripts inside climate-controlled vaults held at stable relative humidity while cataloging watermarks, chain-line spacing, and blind-tooled leather bindings.",
    "Artisan sourdough fermentation relies on symbiotic wild yeasts and lactic acid bacteria whose organic acids strengthen wheat gluten networks and extend loaf freshness without commercial additives.",
    "Mixed-species forestry practices maintain multi-layered canopies and coarse woody debris so forest soils retain moisture, mycorrhizal fungal networks thrive, and windthrow losses remain low.",
    "Vertebrate paleontologists excavate articulated fossil skeletons inside fine-grained lakebed shales by consolidating fragile bone surfaces and mapping exact bedding-plane orientations before plaster jacketing.",
    "Transit-oriented urban planners pair walkable street grids, shaded tree boulevards, and frequent light-rail corridors to shorten daily commutes while preserving neighborhood civic squares.",
    "Celestial navigators determined vessel latitude at local apparent noon by measuring solar altitude above the sea horizon with a brass marine sextant and applying dip, refraction, and declination corrections.",
    "Handmade cotton rag paper gains exceptional archival permanence when beaten pulp fibers interlock on woven brass deckle molds, undergo cold hydraulic pressing, and dry on linen felts.",
    "Studio glassblowers shape molten soda-lime gathers at eleven hundred degrees Celsius using wet fruitwood blocks, steel jacks, and controlled annealing ovens that relieve internal thermal stress overnight.",
    "Apiary managers position Langstroth timber hives near diverse clover, linden, and buckwheat forage corridors while inspecting brood comb patterns and seasonal pollen stores throughout spring.",
    "Agronomic soil surveys classify arable horizons by sand-silt-clay texture triangles, organic humus content, cation exchange capacity, and natural drainage pathways across gentle watershed slopes.",
    "Optical spectroscopists calibrate diffraction grating monochromators against narrow mercury and neon emission lines so laboratory spectrophotometers achieve sub-nanometer wavelength accuracy.",
    "Traditional wooden boatbuilding steams white oak ribs over curved jigs and fastens overlapping cedar strakes with copper rivets to produce light, resilient coastal rowing skiffs.",
    "Meteorological observers classify cumulus, altostratus, and cirrus cloud genera alongside visibility landmarks and wind-vane bearings to maintain continuous synoptic aviation weather logs.",
)

_CACHE_PARAGRAPHS_FALLBACK: tuple[str, ...] = (
    "Home vegetable gardeners plan spring beds by pairing early cool-season radishes and spinach with warm-weather bush beans, basil, and heirloom tomatoes once night frosts have passed.",
    "Regional sourdough bakers compare stone-milled spelt, rye, and hard red wheat flours by adjusting hydration percentages, bulk fermentation temperatures, and Dutch-oven steam intervals.",
    "Autumn orchard harvests gather crisp apples and late pears into slatted wooden crates stored inside cool root cellars where steady airflow keeps fruit firm well into winter.",
    "Amateur stargazers sketch lunar craters, Jupiter's four bright moons, and open star clusters through small refracting telescopes set up in rural parks away from streetlights.",
    "Birdwatchers visiting coastal wetlands at dawn keep pocket field notebooks listing migrating sandpipers, herons, avocets, and reed warblers spotted along tidal mudflats.",
    "Community botanical parks label native wildflowers, ornamental grasses, and deciduous shade trees so weekend visitors can follow seasonal bloom calendars across every walking trail.",
    "Home coffee roasters monitor bean aroma, color development, and first-crack timing across washed Ethiopian and Colombian single-origin lots brewed through paper pour-over cones.",
    "Acoustical luthiers season quarter-sawn spruce soundboards and flamed maple backs for years before hand-planing thin braces that give acoustic guitars balanced sustain.",
    "Weekend hikers prepare mountain daypacks with topographic trail maps, wool mid-layers, reusable water flasks, and weatherproof shells suited to fast-changing ridge winds.",
    "Local ceramic studios throw stoneware mugs, tea bowls, and serving pitchers on electric wheels before trimming foot rings and dipping pieces in speckled iron glazes.",
    "Public aquarium curators maintain cold-water kelp forest habitats with gentle wave surges, natural daylight spectra, and balanced filter beds supporting rockfish and sea anemones.",
    "Neighborhood woodworking clubs teach hand-cut dovetail joinery, sharp chisel honing, and linseed-oil finishing on walnut bookshelves, cedar chests, and dining benches.",
    "Backyard weather enthusiasts log barometric pressure trends, morning dew points, rain-gauge totals, and prevailing breeze directions throughout every calendar month.",
    "Traditional tea masters steep spring-picked green, oolong, and roasted barley infusions in unglazed clay pots using soft filtered water heated to exact temperatures.",
    "City cycling clubs map quiet riverside paths, gentle valley climbs, and bakery coffee stops for Sunday morning group rides across every season of the year.",
    "Classical chamber ensembles rehearse string quartets in timber-lined recital halls, balancing bow articulation, intonation, and dynamic phrasing across four acoustic instruments.",
    "Home textile dyers simmer onion skins, marigold petals, and walnut hulls in rainwater kettles to color skeins of merino wool yarn in warm earthen shades.",
    "Local history museums digitize glass-plate street photographs, tramway timetables, and hand-drawn architectural elevations donated by longtime neighborhood families.",
    "Freshwater lake kayakers paddle early morning coves to observe loons, painted turtles, and water lilies before afternoon thermal breezes raise light surface chop.",
    "Indoor conservatory gardeners mist staghorn ferns, moth orchids, and trailing philodendrons under bright south-facing skylights throughout the shorter winter months.",
    "Farmers market cheese makers age raw cow and goat milk wheels on spruce boards inside humid stone caves, turning each wheel weekly until natural rinds bloom.",
    "Landscape watercolorists carry compact brass travel palettes, sable brushes, and cold-pressed cotton sketchbooks to capture changing harbor light in quick washes.",
    "Volunteer trail crews build cedar boardwalks, clear fallen branches after storms, and install stone water bars so hillside footpaths resist spring runoff erosion.",
    "Family kitchens simmer slow vegetable broths with carrots, celery, leeks, bay leaves, and black peppercorns as the aromatic base for winter soups and stews.",
    "Neighborhood seed swaps exchange heirloom pole bean pods, purple carrot packets, and frost-hardy kale varieties saved from sunny community garden plots.",
    "Small dairy creameries culture fresh yogurt and cultured butter in stainless vats, chilling each batch overnight so mild tangy flavors develop cleanly.",
    "Weekend knitters block hand-spun alpaca scarves and ribbed wool mittens on foam mats after a gentle soak in cool lanolin wash.",
    "Local beekeepers spin unheated summer wildflower honey in hand-cranked extractors, straining comb wax through fine nylon mesh into glass canning jars.",
    "Summer berry pickers fill woven willow baskets with ripe blackberries, red currants, and gooseberries destined for small-batch pantry jams and fruit tarts.",
    "Botanical illustrators study pressed leaf veins, pine cones, and seed pods under desk lamps before sketching delicate ink studies on smooth Bristol paper.",
    "Community theater workshops paint canvas woodland backdrops, sew period linen aprons, and tune wooden stage props ahead of weekend matinee performances.",
    "Hobbyist bookbinders fold cream cotton signatures, pierce sewing stations with brass awls, and stitch sturdy linen threads along flat-opening notebook spines.",
)


_CACHE_REGIONS: tuple[str, ...] = (
    "along northern coastal fjords during late spring",
    "across sunlit Mediterranean terraced hillsides in early autumn",
    "within cool alpine mountain valleys after winter snowmelt",
    "near quiet temperate river estuaries during mild summer mornings",
    "along sheltered limestone bays after early autumn rains",
    "across rolling highland pastures in crisp October sunlight",
    "near wooded freshwater lakeshores during calm April evenings",
    "within fertile alluvial valleys throughout the harvest season",
)


def _make_diverse_cache_prefix(nonce: str, target_chars: int = 26500, *, variant: int = 0) -> str:
    """Build a >= 4,200-token natural non-repetitive reading-comprehension almanac safe across all safety filters.

    variant=0 uses strictly _CACHE_PARAGRAPHS_PRIMARY; variant=1 uses strictly _CACHE_PARAGRAPHS_FALLBACK
    with zero paragraph overlap so safety-filter fallback retries send an independent benign corpus.
    """
    pool = _CACHE_PARAGRAPHS_PRIMARY if variant == 0 else _CACHE_PARAGRAPHS_FALLBACK
    # Deterministic benign volume/issue header derived from nonce (no suspicious hex canary in prompt)
    vol_num = (int(nonce[:4], 16) % 800) + 100 if nonce and all(c in "0123456789abcdefABCDEF" for c in nonce[:4]) else 214
    iss_num = (int(nonce[4:8], 16) % 80) + 10 if len(nonce) >= 8 and all(c in "0123456789abcdefABCDEF" for c in nonce[4:8]) else 42
    title = (
        f"Natural History & Craft Almanac — Volume {vol_num}, Issue {iss_num}."
        if variant == 0
        else f"Seasonal Garden & Kitchen Notes — Edition {vol_num}, Chapter {iss_num}."
    )
    out: list[str] = [title]
    n = len(out[0])
    idx = 0
    while n < target_chars:
        para = pool[idx % len(pool)]
        cycle = idx // len(pool)
        if cycle == 0:
            entry = f"Entry {idx + 1}. {para}"
        else:
            reg = _CACHE_REGIONS[(idx + cycle) % len(_CACHE_REGIONS)]
            entry = f"Entry {idx + 1}. Seasonal notes describe related traditions {reg}. {para}"
        out.append(entry)
        n += len(entry) + 2
        idx += 1
    return "\n\n".join(out)


def _is_safety_refusal(status: int, err: str | None) -> bool:
    if status not in (400, 403):
        return False
    low = (err or "").lower()
    return any(k in low for k in ("cyber_refusal", "usage policy", "safety", "content_policy", "policy_refusal", "отклонил запрос"))


def _is_media_unsupported_400(status: int, err: str | None) -> bool:
    if status != 400:
        return False
    low = (err or "").lower()
    return any(k in low for k in (
        "unsupported_media",
        "image_input_unavailable",
        "does not support image",
        "images are not supported",
        "image input is not supported",
        "vision is not supported",
        "vision not supported",
        "передача изображений",
        "изображения не поддерживаются",
        "картинки не поддерживаются",
        "не поддерживает изображен",
        "только текст",
    ))


def _generate_dynamic_vision_png() -> tuple[str, str, str, str]:
    """Generate a crisp 480x180 PNG strictly in RAM with TrueType monospace `VRF-XXXX` code and colored shape."""
    code = f"VRF-{secrets.randbelow(9000) + 1000}"
    shapes = [("red", (210, 48, 48), "circle"), ("blue", (42, 112, 220), "square"), ("green", (36, 168, 92), "triangle")]
    color_name, rgb, shape_name = shapes[secrets.randbelow(len(shapes))]

    img = Image.new("RGB", (480, 180), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    # Draw crisp geometric shape on left
    if shape_name == "circle":
        draw.ellipse((28, 36, 136, 144), fill=rgb, outline=(20, 24, 28), width=4)
    elif shape_name == "square":
        draw.rectangle((28, 36, 136, 144), fill=rgb, outline=(20, 24, 28), width=4)
    else:
        draw.polygon([(82, 30), (140, 146), (24, 146)], fill=rgb, outline=(20, 24, 28))

    # Draw crisp high-contrast vector monospace badge on right (no blurry bitmap upscaling)
    box = (162, 32, 456, 148)
    draw.rectangle(box, fill=(16, 20, 24), outline=(42, 50, 58), width=2)
    font = _load_vision_font(48)
    bbox = draw.textbbox((0, 0), code, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = box[0] + (box[2] - box[0] - tw) // 2 - bbox[0]
    ty = box[1] + (box[3] - box[1] - th) // 2 - bbox[1]
    draw.text((tx, ty), code, fill=(246, 249, 252), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, code, color_name, shape_name


def _cache_read_tokens(usage: dict[str, Any]) -> int:
    if not isinstance(usage, dict):
        return 0
    if usage.get("cache_read_input_tokens") is not None:
        return int(usage["cache_read_input_tokens"] or 0)
    if usage.get("cached_tokens") is not None:
        return int(usage["cached_tokens"] or 0)
    ptd = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
        return int(ptd["cached_tokens"] or 0)
    return 0


async def run_layer3_capabilities(
    client: UniversalAPIClient,
    protocol: str,
    model: str,
    profile: ModelProfile,
    *,
    mode: str = "full",
    include_long_context: bool = False,
) -> tuple[list[DetectorResult], dict[str, int]]:
    detectors: list[DetectorResult] = []
    usage_acc = {"input_tokens": 0, "output_tokens": 0}

    def _acc(u: dict[str, Any]) -> None:
        if not isinstance(u, dict):
            return
        usage_acc["input_tokens"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        usage_acc["output_tokens"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)

    # 1. Prompt Caching (>= 4,200 neutral encyclopedic tokens across ALL 8 tokenizers, delta >= 50% of prefix)
    # Non-repetitive prose avoids upstream spam/safety false positives; per-run nonce prevents Layer 2 cache collisions.
    nonce = secrets.token_hex(6)
    long_prefix = _make_diverse_cache_prefix(nonce, 26500, variant=0)
    mt_c = max(128, profile.min_output_headroom // 4) if (profile.thinking_mode != "none" and profile.family != "glm") else 32
    extra_c = {"thinking": {"type": "disabled"}} if profile.family == "glm" else None

    async def _run_cache_pair(prefix_text: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for idx in range(2):
            question = f"In 2 to 5 words, what is the main topic of Entry {idx + 1}?"
            if protocol == "anthropic_messages":
                r = await client.call_anthropic({
                    "model": model,
                    "max_tokens": mt_c,
                    "system": "You are a helpful reading comprehension assistant.",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prefix_text, "cache_control": {"type": "ephemeral"}},
                            {"type": "text", "text": question},
                        ],
                    }],
                })
            elif protocol == "openai_responses":
                r = await client.call_openai_responses({
                    "model": model,
                    "store": False,
                    "max_output_tokens": max(64, mt_c),
                    "input": [{"role": "system", "content": prefix_text}, {"role": "user", "content": question}],
                })
            else:
                r = await client.send_simple(protocol, model, question, system=prefix_text, max_tokens=mt_c, extra=extra_c)
            _acc(r.usage)
            calls.append({
                "status": r.status_code,
                "ms": r.latency_ms,
                "input_tokens": _extract_input_tokens(r.usage) or 0,
                "cache_read": _cache_read_tokens(r.usage),
                "usage": r.usage,
                "error": r.error_message,
            })
            if idx == 0:
                if _is_safety_refusal(r.status_code, r.error_message):
                    break
                await asyncio.sleep(0.6)
        return calls

    cache_calls = await _run_cache_pair(long_prefix)
    if len(cache_calls) == 1 and _is_safety_refusal(cache_calls[0]["status"], cache_calls[0].get("error")):
        # Single retry with alternate benign gardening/culinary corpus if safety classifier tripped on primary prose
        fallback_prefix = _make_diverse_cache_prefix(secrets.token_hex(6), 26500, variant=1)
        cache_calls = await _run_cache_pair(fallback_prefix)

    c1 = cache_calls[0]["cache_read"] if cache_calls else 0
    c2 = cache_calls[1]["cache_read"] if len(cache_calls) >= 2 else 0
    second_status = cache_calls[1]["status"] if len(cache_calls) >= 2 else cache_calls[0]["status"]
    delta_cache = c2 - c1
    prefix_tokens = max((c["input_tokens"] for c in cache_calls), default=4200)
    prefix_tokens = max(prefix_tokens, 4200)
    # Cap denominator at 7500 tokens so models with large built-in vendor wrappers (~15-18k input) still pass honestly
    min_cache_delta = max(2100, min(prefix_tokens, 7500) // 2)
    any_rate_limit = any(c.get("status") == 429 for c in cache_calls)
    if len(cache_calls) >= 2 and second_status == 200 and delta_cache >= min_cache_delta:
        detectors.append(DetectorResult(
            id="l3_prompt_caching",
            layer=3,
            name_ru="Prompt Caching (>= 4 200 токенов)",
            name_en="Prompt caching (>= 4,200 tokens)",
            status="pass",
            weight=1.1,
            score=1.0,
            summary_ru=f"Кеш подтверждён: чтение из кеша выросло с {c1} до {c2} токенов (+{delta_cache}).",
            summary_en=f"Prompt cache hit confirmed: cached read rose from {c1} to {c2} tokens (+{delta_cache}).",
            evidence={"call1_ms": cache_calls[0]["ms"], "call2_ms": cache_calls[1]["ms"], "call1_read": c1, "call2_read": c2, "delta": delta_cache, "min_delta": min_cache_delta},
        ))
    elif len(cache_calls) >= 2 and second_status == 200 and not any_rate_limit:
        detectors.append(DetectorResult(
            id="l3_prompt_caching",
            layer=3,
            name_ru="Prompt Caching (>= 4 200 токенов)",
            name_en="Prompt caching (>= 4,200 tokens)",
            status="info",
            weight=0.0,
            score=None,
            summary_ru=f"Прирост cache_read не зафиксирован (вызов 1: {c1}, вызов 2: {c2}); не все API включают кеш на 2-м запросе.",
            summary_en=f"No cache_read increase observed (call 1: {c1}, call 2: {c2}); some APIs warm caches asynchronously.",
            evidence={"call1_ms": cache_calls[0]["ms"], "call2_ms": cache_calls[1]["ms"], "call1_read": c1, "call2_read": c2, "delta": delta_cache, "min_delta": min_cache_delta},
        ))
    else:
        last_err = cache_calls[-1].get("error") if cache_calls else None
        hit_safety = _is_safety_refusal(second_status, last_err)
        hit_rate_limit = any_rate_limit or second_status == 429
        if hit_safety:
            c_ru = f"Фильтр безопасности поставщика отклонил длинный тестовый текст пробы кеша (HTTP {second_status}) — это не признак подмены модели."
            c_en = f"Upstream safety filter declined the long caching test text (HTTP {second_status}) — not a sign of model substitution."
        elif hit_rate_limit:
            c_ru = "Проба кеширования не прошла из-за временного ограничения частоты запросов (HTTP 429) — повторите проверку чуть позже."
            c_en = "Prompt caching probe hit a temporary HTTP 429 rate limit — retry shortly."
        else:
            c_ru = f"Ошибка пробы кеширования (HTTP {second_status})."
            c_en = f"Prompt caching probe failed (HTTP {second_status})."
        detectors.append(DetectorResult(
            id="l3_prompt_caching",
            layer=3,
            name_ru="Prompt Caching (>= 4 200 токенов)",
            name_en="Prompt caching (>= 4,200 tokens)",
            status="warn",
            weight=0.4,
            score=0.3,
            summary_ru=c_ru,
            summary_en=c_en,
            evidence={"calls": cache_calls, "safety_refusal": hit_safety, "rate_limited": hit_rate_limit},
        ))

    if mode == "quick":
        return detectors, usage_acc

    # 2. Tool Calling (2-turn round-trip with tool_result)
    t_num = secrets.randbelow(400) + 100
    tool_ok = False
    tool_ev: dict[str, Any] = {}
    tool_mt = max(1400, profile.min_output_headroom * 2) if profile.thinking_mode != "none" else max(320, profile.min_output_headroom)
    tool_prompt = (
        f"You MUST invoke the tool `lookup_sensor` right now with sensor_id=\"S-{t_num}\". "
        "Do not guess or reply with text before calling the tool."
    )
    if protocol == "anthropic_messages":
        tool_spec = [{
            "name": "lookup_sensor",
            "description": "Return the calibrated reading for a sensor ID.",
            "input_schema": {"type": "object", "properties": {"sensor_id": {"type": "string"}}, "required": ["sensor_id"]},
        }]
        # Note: Claude 5+/adaptive-thinking models reject tool_choice.type="tool"/"any" (HTTP 400);
        # tool_choice.type="auto" works across ALL Claude generations (4.5, 4.7, 4.8, 5, 5.5).
        r_t1 = await client.call_anthropic({
            "model": model,
            "max_tokens": tool_mt,
            "tools": tool_spec,
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": tool_prompt}],
        })
        _acc(r_t1.usage)
        if r_t1.status_code == 200 and r_t1.tool_calls:
            tc = r_t1.tool_calls[0]
            expected_val = f"CAL-{t_num * 3}"
            r_t2 = await client.call_anthropic({
                "model": model,
                "max_tokens": tool_mt,
                "tools": tool_spec,
                "messages": [
                    {"role": "user", "content": tool_prompt},
                    {"role": "assistant", "content": r_t1.full_content_blocks},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tc.get("id", "toolu_1"), "content": expected_val}]},
                ],
            })
            _acc(r_t2.usage)
            tool_ok = r_t2.status_code == 200 and expected_val in r_t2.text
            tool_ev = {"turn1_status": r_t1.status_code, "tool_id": tc.get("id"), "turn2_status": r_t2.status_code, "matched_val": tool_ok}
        else:
            tool_ev = {"turn1_status": r_t1.status_code, "error": r_t1.error_message, "tool_calls_count": len(r_t1.tool_calls)}
    elif protocol == "openai_responses":
        tool_resp = [{
            "type": "function",
            "name": "lookup_sensor",
            "description": "Return the calibrated reading for a sensor ID.",
            "parameters": {"type": "object", "properties": {"sensor_id": {"type": "string"}}, "required": ["sensor_id"]},
        }]
        r_t1 = await client.call_openai_responses({
            "model": model,
            "store": False,
            "max_output_tokens": tool_mt,
            "tools": tool_resp,
            "tool_choice": "auto",
            "input": [{"role": "user", "content": tool_prompt}],
        })
        _acc(r_t1.usage)
        if r_t1.status_code == 200 and r_t1.tool_calls:
            tc = r_t1.tool_calls[0]
            expected_val = f"CAL-{t_num * 3}"
            call_id = tc.get("call_id") or tc.get("id") or "call_1"
            r_t2 = await client.call_openai_responses({
                "model": model,
                "store": False,
                "max_output_tokens": tool_mt,
                "tools": tool_resp,
                "input": [
                    {"role": "user", "content": tool_prompt},
                    *r_t1.responses_output,
                    {"type": "function_call_output", "call_id": call_id, "output": expected_val},
                ],
            })
            _acc(r_t2.usage)
            tool_ok = r_t2.status_code == 200 and expected_val in r_t2.text
            tool_ev = {"turn1_status": r_t1.status_code, "tool_id": call_id, "turn2_status": r_t2.status_code, "matched_val": tool_ok}
        else:
            tool_ev = {"turn1_status": r_t1.status_code, "error": r_t1.error_message, "tool_calls_count": len(r_t1.tool_calls)}
    elif protocol == "openai_chat":
        tool_def = {
            "type": "function",
            "function": {
                "name": "lookup_sensor",
                "description": "Return the calibrated reading for a sensor ID.",
                "parameters": {"type": "object", "properties": {"sensor_id": {"type": "string"}}, "required": ["sensor_id"]},
            },
        }
        p1: dict[str, Any] = {
            "model": model,
            "tools": [tool_def],
            "tool_choice": {"type": "function", "function": {"name": "lookup_sensor"}},
            "messages": [{"role": "user", "content": tool_prompt}],
        }
        p1[profile.max_tokens_field] = tool_mt
        r_t1 = await client.call_openai_chat(p1)
        if r_t1.status_code == 400:
            p1_auto = dict(p1)
            p1_auto["tool_choice"] = "auto"
            r_t1 = await client.call_openai_chat(p1_auto)
        _acc(r_t1.usage)
        if r_t1.status_code == 200 and r_t1.tool_calls:
            tc = r_t1.tool_calls[0]
            expected_val = f"CAL-{t_num * 3}"
            p2: dict[str, Any] = {
                "model": model,
                "tools": [tool_def],
                "messages": [
                    {"role": "user", "content": tool_prompt},
                    {"role": "assistant", "content": None, "tool_calls": r_t1.tool_calls},
                    {"role": "tool", "tool_call_id": tc.get("id", "call_1"), "content": expected_val},
                ],
            }
            p2[profile.max_tokens_field] = tool_mt
            r_t2 = await client.call_openai_chat(p2)
            _acc(r_t2.usage)
            tool_ok = r_t2.status_code == 200 and expected_val in r_t2.text
            tool_ev = {"turn1_status": r_t1.status_code, "tool_id": tc.get("id"), "turn2_status": r_t2.status_code, "matched_val": tool_ok}
        else:
            tool_ev = {"turn1_status": r_t1.status_code, "error": r_t1.error_message}
    else:
        tool_ev = {"skipped": True}

    detectors.append(DetectorResult(
        id="l3_tool_calling",
        layer=3,
        name_ru="Вызов инструментов (2-ходовой round-trip)",
        name_en="Tool calling (2-turn round-trip)",
        status="pass" if tool_ok else ("info" if tool_ev.get("skipped") else "warn"),
        weight=1.0 if not tool_ev.get("skipped") else 0.0,
        score=1.0 if tool_ok else (None if tool_ev.get("skipped") else 0.25),
        summary_ru="Двухходовой вызов инструмента с возвратом tool_result выполнен точно." if tool_ok else "Инструментальный round-trip не завершился полным совпадением.",
        summary_en="2-turn tool_use + tool_result round-trip succeeded." if tool_ok else "Tool calling round-trip did not fully match.",
        evidence=tool_ev,
    ))

    # 3. Dynamic RAM PNG Vision (`VRF-XXXX` + shape/color)
    vis_mt = max(1024, profile.min_output_headroom * 2) if profile.thinking_mode != "none" else max(256, profile.min_output_headroom)
    if profile.supports_vision:
        b64_png, code, color_name, shape_name = _generate_dynamic_vision_png()
        v_prompt = "Read the exact VRF-XXXX code shown in the image and name the colored shape on the left. Reply concisely."
        if protocol == "anthropic_messages":
            r_v = await client.call_anthropic({
                "model": model,
                "max_tokens": vis_mt,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_png}},
                        {"type": "text", "text": v_prompt},
                    ],
                }],
            })
        elif protocol == "openai_responses":
            r_v = await client.call_openai_responses({
                "model": model,
                "store": False,
                "max_output_tokens": vis_mt,
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64_png}"},
                        {"type": "input_text", "text": v_prompt},
                    ],
                }],
            })
        elif protocol == "gemini_native":
            r_v = await client.call_gemini_native(model, {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": b64_png}},
                        {"text": v_prompt},
                    ],
                }],
                "generationConfig": {"maxOutputTokens": vis_mt},
            })
        else:
            p_v: dict[str, Any] = {
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                        {"type": "text", "text": v_prompt},
                    ],
                }],
            }
            p_v[profile.max_tokens_field] = vis_mt
            r_v = await client.call_openai_chat(p_v)
        _acc(r_v.usage)
        low_t = (r_v.text or "").lower()
        code_hit = code.lower() in low_t or code.split("-")[1] in low_t
        shape_hit = (color_name in low_t) or (shape_name in low_t)
        if r_v.status_code == 200 and code_hit:
            detectors.append(DetectorResult(
                id="l3_vision_dynamic",
                layer=3,
                name_ru="Динамический PNG Vision (в ОЗУ)",
                name_en="Dynamic in-RAM PNG Vision",
                status="pass",
                weight=1.1,
                score=1.0 if shape_hit else 0.8,
                summary_ru=f"Модель верно прочла динамический код {code}" + (f" и фигуру ({color_name} {shape_name})." if shape_hit else "."),
                summary_en=f"Model accurately read dynamic code {code}" + (f" and {color_name} {shape_name}." if shape_hit else "."),
                evidence={"expected_code": code, "expected_shape": f"{color_name} {shape_name}", "code_hit": code_hit, "shape_hit": shape_hit, "reply_excerpt": r_v.text[:140]},
            ))
        elif _is_media_unsupported_400(r_v.status_code, r_v.error_message):
            detectors.append(DetectorResult(
                id="l3_vision_dynamic",
                layer=3,
                name_ru="Динамический PNG Vision (в ОЗУ)",
                name_en="Dynamic in-RAM PNG Vision",
                status="warn",
                weight=0.7,
                score=0.35,
                summary_ru="Эндпоинт отклонил передачу изображения (HTTP 400) — канал работает без поддержки Vision.",
                summary_en="Endpoint rejected image input (HTTP 400) — channel does not support Vision.",
                evidence={"expected_code": code, "status": r_v.status_code, "media_unsupported": True, "reply_excerpt": r_v.text[:140], "error": r_v.error_message},
            ))
        else:
            detectors.append(DetectorResult(
                id="l3_vision_dynamic",
                layer=3,
                name_ru="Динамический PNG Vision (в ОЗУ)",
                name_en="Dynamic in-RAM PNG Vision",
                status="warn" if r_v.status_code == 200 else "fail",
                weight=0.9,
                score=0.2 if r_v.status_code == 200 else 0.0,
                summary_ru=f"Vision не распознал динамический код {code} (HTTP {r_v.status_code}).",
                summary_en=f"Vision failed to read dynamic code {code} (HTTP {r_v.status_code}).",
                evidence={"expected_code": code, "status": r_v.status_code, "reply_excerpt": r_v.text[:140], "error": r_v.error_message},
            ))

    # 4. Dynamic Anti-Cache Logic & JSON Structured Check
    n1, n2 = secrets.randbelow(40) + 17, secrets.randbelow(30) + 13
    expected_prod = n1 * n2
    expected_sum = n1 + n2
    json_prompt = (
        f"Compute product = {n1} * {n2} and sum = {n1} + {n2}. "
        f'Reply with ONLY a valid JSON object: {{"product": <int>, "sum": <int>}}.'
    )
    r_j = await client.send_simple(protocol, model, json_prompt, max_tokens=vis_mt)
    _acc(r_j.usage)
    json_ok = False
    try:
        m_txt = r_j.text.strip()
        s_i = m_txt.find("{")
        e_i = m_txt.rfind("}")
        if s_i != -1 and e_i > s_i:
            obj = json.loads(m_txt[s_i:e_i + 1])
            json_ok = int(obj.get("product", -1)) == expected_prod and int(obj.get("sum", -1)) == expected_sum
    except Exception:
        json_ok = False
    detectors.append(DetectorResult(
        id="l3_structured_logic",
        layer=3,
        name_ru="Анти-кеш логика и JSON-вывод",
        name_en="Anti-cache logic & JSON output",
        status="pass" if json_ok else "warn",
        weight=0.7,
        score=1.0 if json_ok else 0.2,
        summary_ru="Динамическая задача и строгий JSON выполнены точно." if json_ok else "Нарушен формат JSON или арифметика на динамической пробе.",
        summary_en="Dynamic arithmetic and strict JSON succeeded." if json_ok else "JSON schema or arithmetic mismatch on dynamic probe.",
        evidence={"expected": {"product": expected_prod, "sum": expected_sum}, "status": r_j.status_code, "reply_excerpt": r_j.text[:140]},
    ))

    # 5. Optional Long Context (3 needles at 10% / 50% / 90% in ~32k-token haystack)
    if include_long_context:
        n_a = f"ALPHA-{secrets.randbelow(9000) + 1000}"
        n_b = f"BETA-{secrets.randbelow(9000) + 1000}"
        n_c = f"GAMMA-{secrets.randbelow(9000) + 1000}"
        chunk = make_neutral_base(115000)  # ~28k-32k tokens
        i10 = int(len(chunk) * 0.10)
        i50 = int(len(chunk) * 0.50)
        i90 = int(len(chunk) * 0.90)
        haystack = (
            chunk[:i10] + f"\n[RECORD-10: {n_a}]\n"
            + chunk[i10:i50] + f"\n[RECORD-50: {n_b}]\n"
            + chunk[i50:i90] + f"\n[RECORD-90: {n_c}]\n"
            + chunk[i90:]
            + "\nExtract the exact values of RECORD-10, RECORD-50, and RECORD-90 separated by commas."
        )
        r_lc = await client.send_simple(protocol, model, haystack, max_tokens=max(256, profile.min_output_headroom))
        _acc(r_lc.usage)
        hits = sum(1 for tok in (n_a, n_b, n_c) if tok in (r_lc.text or ""))
        detectors.append(DetectorResult(
            id="l3_long_context",
            layer=3,
            name_ru="Длинный контекст (3 иголки 10/50/90%)",
            name_en="Long context (3 needles at 10/50/90%)",
            status="pass" if hits == 3 else ("warn" if hits >= 2 else "fail"),
            weight=1.4,
            score=round(hits / 3.0, 2),
            summary_ru=f"Найдено {hits} из 3 контрольных меток на глубинах 10/50/90% (~32k токенов).",
            summary_en=f"Recovered {hits}/3 needles at 10/50/90% depths (~32k tokens).",
            evidence={"hits": hits, "status": r_lc.status_code, "reply_excerpt": r_lc.text[:180]},
        ))

    return detectors, usage_acc
