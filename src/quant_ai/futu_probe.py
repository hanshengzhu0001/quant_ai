"""Read-only probe of what a local Futu OpenD session can provide.

Run after logging in to OpenD (127.0.0.1:11111):
    python -m quant_ai.futu_probe
No orders are placed. No credentials are read or stored here: login happens in OpenD.
"""

import json

HOST, PORT = "127.0.0.1", 11111
SAMPLE = ["US.AAPL", "US.OMER", "US.MTH", "US.CDE"]  # one mega-cap plus names from the ADR 0076 book


def probe():
    from futu import RET_OK, OpenQuoteContext, OpenSecTradeContext, TrdMarket

    out = {}
    q = OpenQuoteContext(host=HOST, port=PORT)
    try:
        ret, data = q.get_global_state()
        out["global_state"] = data if ret == RET_OK else f"error: {data}"
        ret, data = q.get_market_snapshot(SAMPLE)
        out["snapshot"] = (
            data[["code", "last_price", "update_time"]].to_dict("records") if ret == RET_OK else f"error: {data}"
        )
        ret, data = q.get_user_info()
        if ret == RET_OK:
            out["quote_rights"] = {k: v for k, v in dict(data).items() if "qot" in k.lower() or "right" in k.lower()}
    finally:
        q.close()

    t = OpenSecTradeContext(filter_trdmarket=TrdMarket.US, host=HOST, port=PORT)
    try:
        ret, data = t.get_acc_list()
        out["accounts"] = (
            data[["acc_id", "trd_env", "acc_type", "acc_status"]].astype(str).to_dict("records")
            if ret == RET_OK else f"error: {data}"
        )
        ret, data = t.get_margin_ratio(code_list=SAMPLE[1:])
        if ret == RET_OK:
            cols = [c for c in data.columns if c in ("code", "is_short_permit", "short_pool_remain", "short_fee_rate")]
            out["short_info"] = data[cols].to_dict("records")
        else:
            out["short_info"] = f"error: {data}"
    finally:
        t.close()
    return out


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, default=str, ensure_ascii=False))
