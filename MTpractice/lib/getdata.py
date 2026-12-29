"""getdata.py - earthquake information (USGS) and broadband waveforms (FDSN data centers).  Needs ObsPy and the internet."""
import contextlib, json, os, sys, urllib.request
import numpy as np
from mtlib import delta_azimuth

PRE_FILT = (0.002, 0.004, 2.0, 3.0)                          # keep 0.004 - 2 Hz when the response is removed
BEFORE, AFTER = 300.0, 600.0                                  # seconds before / after the origin time


@contextlib.contextmanager
def quiet():
    """Hide the messages of the C library that calculates the response."""
    sys.stderr.flush(); sys.stdout.flush(); keep = [os.dup(1), os.dup(2)]; null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1); os.dup2(null, 2); yield
    finally:
        os.dup2(keep[0], 1); os.dup2(keep[1], 2); [os.close(k) for k in keep + [null]]


def next_station(rest, taken, far):
    """The next station to try: near, and in a direction where we do not have a station yet."""
    def score(c):
        gap = min([180.0] + [abs((c[1] - o[1] + 180) % 360 - 180) for o in taken])
        return -min(gap, 40.0) / 40.0 + c[0] / far
    return min(rest, key=score)


def process(st, inv, t0, sacdir, lat, lon, depth):
    """One station: remove the response, rotate to Z, N, E and write SAC files.  Returns True, or a note."""
    from obspy.core import AttribDict
    st = st.copy(); st.merge(method=1)
    if any(np.ma.is_masked(tr.data) for tr in st):
        return "skipped: gap in the data"
    if max(np.abs(tr.data).max() for tr in st) > 0.95 * 2 ** 23:
        return "skipped: clipped (24-bit digitizer, max 8388608 counts)"
    note = set()
    st.detrend("demean")
    for tr in st:                                             # check the response before we use it
        r = inv.get_response(tr.id, tr.stats.starttime)
        total = np.prod([g.stage_gain or 1.0 for g in r.response_stages])
        ratio = total / r.instrument_sensitivity.value        # must be 1: product of all stages / reported sensitivity
        if not 0.8 < ratio < 1.25:                            # e.g. the digitizer gain is written twice
            tr.data = tr.data * ratio
            note.add("OK, but gain in the response file is %.2g times too large: corrected" % ratio)
    st.taper(0.05, max_length=60)
    with quiet():
        st.remove_response(inventory=inv, output="VEL", pre_filt=PRE_FILT)
    st.rotate("->ZNE", inventory=inv)
    if {tr.stats.channel[-1] for tr in st} != set("ZNE"):
        return "skipped: three components are not complete"
    os.makedirs(sacdir, exist_ok=True)
    for tr in st:
        c = inv.get_coordinates(tr.id[:-1] + "Z", tr.stats.starttime)
        tr.data = tr.data.astype("f4")
        tr.stats.sac = AttribDict(stla=c["latitude"], stlo=c["longitude"], evla=lat, evlo=lon, evdp=depth,
                                  b=0.0, o=float(t0 - tr.stats.starttime), lcalda=0)
        tr.write(os.path.join(sacdir, "%s.%s.sac" % (tr.stats.station, tr.stats.channel)), format="SAC")
    return "; ".join(sorted(note)) or True


def fetch(origin, epicenter, depth, sacdir, distance=(50, 450), client="EARTHSCOPE", networks="*", nmax=16, only_list=False):
    """Download, check and save the records of up to nmax good stations.  Returns the list of the networks that were used."""
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    (lat, lon), t0 = epicenter, UTCDateTime(origin)
    cl = Client(client)
    inv = cl.get_stations(network=networks, channel="BH?,HH?", latitude=lat, longitude=lon, minradius=distance[0] / 111.19,
                          maxradius=distance[1] / 111.19, starttime=t0 - BEFORE, endtime=t0 + AFTER, level="response")
    cands = {}
    for net in inv:
        for sta in net:
            d, az = delta_azimuth(lat, lon, sta.latitude, sta.longitude)
            for band in ("BH", "HH"):                          # BH (20-40 Hz) is enough
                loc = sorted({c.location_code for c in sta if c.code.startswith(band)})
                if loc:
                    cands.setdefault((round(float(d), 1), round(float(az), 1), net.code, sta.code), (loc[0], band))
    print("%d stations between %g and %g km" % (len(cands), *distance))
    rest, taken = list(cands), []
    if not rest:
        return []
    far = max(c[0] for c in rest)
    while rest and len(taken) < nmax:
        k = next_station(rest, taken, far); rest.remove(k)
        d, az, net, sta = k; loc, band = cands[k]; msg = ""
        if only_list:
            taken.append(k)
        else:
            try:
                st = cl.get_waveforms(net, sta, loc, band + "?", t0 - BEFORE, t0 + AFTER)
                r = process(st, inv, t0, sacdir, lat, lon, depth); msg = "OK" if r is True else r
                if not msg.startswith("skipped"):
                    taken.append(k)
            except Exception as e:                             # no data, no response, ...: go to the next station
                msg = "skipped: " + str(e).strip().split("\n")[0][:60]
        print("%-3s %-5s %-2s %s  %7.1f km  %6.1f deg  %s" % (net, sta, loc or "--", band, d, az, msg), flush=True)
    used = sorted({k[2] for k in taken})
    if not only_list:
        print("\nNetworks used (cite them in your report):")
        for net in inv:
            if net.code in used:
                doi = [str(i) for i in (net.identifiers or [])]
                print("  %-3s %s  %s" % (net.code, net.description or "", " ".join(doi)))
    return used


def usgs_event(event_id):
    """Origin, epicenter, depth and the moment tensors of the USGS for one event ID, e.g. us7000gxlu."""
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventid=" + event_id
    j = json.load(urllib.request.urlopen(url, timeout=60)); p = j["properties"]; lon, lat, dep = j["geometry"]["coordinates"]
    t = np.datetime64(int(p["time"]), "ms")
    ev = dict(id=event_id, place=p["place"], mag=p["mag"], origin=str(t), epicenter=(lat, lon), depth=dep, solutions=[])
    for m in p.get("products", {}).get("moment-tensor", []):
        q = m["properties"]; g = lambda k: float(q[k]) if q.get(k) not in (None, "") else np.nan
        tc = q.get("derived-eventtime", "")
        ev["solutions"].append(dict(
            name="USGS " + q.get("derived-magnitude-type", ""), Mw=g("derived-magnitude"), lat=g("derived-latitude") or np.nan, lon=g("derived-longitude") or np.nan,
            depth=g("derived-depth"), time=float((np.datetime64(tc.rstrip("Z")) - t) / np.timedelta64(1, "ms")) / 1e3 if tc[:4] > "1970" else np.nan,
            planes=[tuple(g("nodal-plane-%d-%s" % (k, a)) for a in ("strike", "dip", "rake")) for k in (1, 2)]))
    return ev
