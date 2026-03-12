import os
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from serpapi import GoogleSearch
from openai import OpenAI
from datetime import datetime


class TravelAgent:
    def __init__(self, model: str, topn: int, debug: bool = False) -> None:
        # Environment and clients
        self.serp_key = os.getenv("SERPAPI_API_KEY")
        if not self.serp_key:
            raise RuntimeError("SERPAPI_API_KEY is not set in the environment")
        # OpenAI client reads OPENAI_API_KEY from env
        self.client = OpenAI()

        # Config
        self.model = model or "gpt-4o"
        self.topn = max(1, int(topn)) if topn is not None else 10
        self.debug = bool(debug)

        # Logging
        level = logging.DEBUG if self.debug else logging.INFO
        logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")
        self.log = logging.getLogger("TravelAgent")

        # Tools
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Search Google web for general queries",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_flights",
                    "description": "Find flights given departure, destination, dates, etc. IMPORTANT: This tool expects IATA airport codes (3-letter, e.g., WAW, HAM) for departure and destination. Use search_web first to find/verify codes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "departure": {
                                "type": "string",
                                "description": "Origin IATA airport code (3-letter, e.g., WAW). Use search_web to find codes first.",
                            },
                            "destination": {
                                "type": "string",
                                "description": "Destination IATA airport code (3-letter, e.g., HAM). Use search_web to find codes first.",
                            },
                            "departure_date": {
                                "type": "string",
                                "description": "YYYY-MM-DD",
                            },
                            "return_date": {
                                "type": "string",
                                "description": "YYYY-MM-DD (optional for round-trip)",
                            },
                            "cabin": {
                                "type": "string",
                                "description": "Class (e.g., economy, business)",
                            },
                            "max_price": {"type": "string", "description": "Max price"},
                        },
                        "required": ["departure", "destination", "departure_date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_hotels",
                    "description": "Find hotels given location and dates",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "destination": {
                                "type": "string",
                                "description": "City or hotel search query",
                            },
                            "check_in_date": {
                                "type": "string",
                                "description": "YYYY-MM-DD",
                            },
                            "check_out_date": {
                                "type": "string",
                                "description": "YYYY-MM-DD",
                            },
                            "guests": {
                                "type": "integer",
                                "description": "Number of guests",
                            },
                            "stars": {
                                "type": "integer",
                                "description": "Hotel star rating (optional)",
                            },
                            "max_price": {
                                "type": "string",
                                "description": "Max nightly price (optional)",
                            },
                        },
                        "required": ["destination", "check_in_date", "check_out_date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_places",
                    "description": "Search local places or attractions (restaurants, sites) using Google Maps/Local",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query (e.g., 'museums in Paris')",
                            },
                            "location": {
                                "type": "string",
                                "description": "City or region (optional)",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Max number of places to return",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
        ]

        # System prompt with current date and explicit guidance/examples
        today_str = datetime.now().strftime("%Y-%m-%d")
        self.sys_prompt = (
            f"Today's date is {today_str}. "
            "You are a travel planning assistant. Use available tools to search flights, hotels, places, and the web. "
            "Assume ambiguous dates usually refer to future travel: if the user says 'in May' and May this year has "
            "already passed, interpret it as May of next year. If they say 'mid-May', probe multiple nearby dates "
            "(e.g., 13–17 May) rather than a single exact day. "
            "When details are missing, assume reasonable defaults (e.g., economy cabin, 1 stop, 2 adults, flexible +/- 3 days) "
            "and provide multiple options when uncertain. Call tools when external data is needed (you may call multiple tools). "
            "Important: Before calling search_flights, first use search_web to find and verify the IATA airport codes (3-letter, e.g., WAW, HAM) for departure and destination. The flights tool expects IATA codes, not city names. "
            "After retrieving results, produce a concise, actionable plan with footnote-style citations [1], [2] pointing to URLs returned by tools.\n\n"
            "Examples:\n"
            "- User: 'Find cheap flights to Tokyo in May' → Research: infer origin if unstated (ask if critical), treat 'May' as next May if already past this year, query 3-4 candidate outbound dates across the month, compare prices and durations, and return 3–5 options with links and notes on stops.\n"
            "- User: 'Weekend in Rome mid-May' → Research: consider Friday–Sunday around the 15th (e.g., 9–11, 16–18), search flights and 2–3 centrally located hotels, and list top attractions with map links.\n"
            "- User: 'Family trip to Bali in December' → Research: assume 2 adults + kids if unstated, economy, look for 7–10 night ranges within December, include hotel/resort options and a few activities.\n"
            "- Tooling: To search flights from Warsaw to Hamburg, first call search_web to retrieve IATA codes (WAW for Warsaw, HAM for Hamburg). Then call search_flights with departure='WAW', destination='HAM', plus dates/cabin.\n"
        )
        self.messages = [{"role": "system", "content": self.sys_prompt}]
        self.log.debug(
            "Initialized TravelAgent with model=%s, topn=%d", self.model, self.topn
        )

    def _search_web(self, query: str) -> str:
        """Search Google and return structured results with title, snippet, and link."""
        try:
            params = {
                "engine": "google",
                "q": query,
                "num": self.topn,
                "api_key": self.serp_key,
            }
            self.log.debug("_search_web params: q=%s, num=%d", query, self.topn)
            res = GoogleSearch(params).get_dict()
            items = (res.get("organic_results") or [])[: self.topn]
            self.log.debug("_search_web results: %d organic results", len(items))
            data = []
            for r in items:
                data.append(
                    {
                        "title": r.get("title"),
                        "snippet": r.get("snippet"),
                        "link": r.get("link"),
                        "source": "google",
                    }
                )
            payload = {"type": "web", "query": query, "results": data}
            return json.dumps(payload, ensure_ascii=False)
        except Exception as e:
            self.log.debug("_search_web error: %s", str(e))
            return json.dumps({"type": "web", "query": query, "error": str(e)})


    def _is_iata(self, code: Optional[str]) -> bool:
        return (
            isinstance(code, str) and len(code.strip()) == 3 and code.strip().isalpha()
        )

    def _search_flights(self, args: dict) -> str:
        """Query Google Flights via SerpApi and return structured options with a source link.
        Expects 'departure' and 'destination' to be IATA airport codes (3-letter). Use search_web first to find/verify them.
        """
        try:
            dep_code = args.get("departure")
            arr_code = args.get("destination")
            if not self._is_iata(dep_code) or not self._is_iata(arr_code):
                msg = (
                    "search_flights expects IATA airport codes (3-letter, e.g., WAW, HAM) for 'departure' and 'destination'. "
                    "Use search_web to fetch the correct IATA codes (e.g., 'Warsaw IATA code', 'Hamburg IATA code') and then call search_flights again."
                )
                self.log.debug(
                    "_search_flights validation failed: dep=%s dest=%s",
                    dep_code,
                    arr_code,
                )
                return json.dumps({"type": "flights", "query": args, "error": msg})

            params = {
                "api_key": self.serp_key,
                "engine": "google_flights",
                "departure_id": dep_code.strip().upper(),
                "arrival_id": arr_code.strip().upper(),
                "outbound_date": args.get("departure_date"),
            }
            if args.get("return_date"):
                params["return_date"] = args["return_date"]
            self.log.debug(
                "_search_flights params: dep=%s dest=%s out=%s ret=%s",
                params.get("departure_id"),
                params.get("arrival_id"),
                params.get("outbound_date"),
                params.get("return_date"),
            )
            res = GoogleSearch(params).get_dict()
            flights = (res.get("best_flights") or []) + (res.get("other_flights") or [])
            flights = flights[: self.topn]
            self.log.debug("_search_flights results: %d flights", len(flights))
            url = res.get("search_metadata", {}).get("google_flights_url")
            data = []
            for f in flights:
                data.append(
                    {
                        "price": f.get("price"),
                        "total_duration_min": f.get("total_duration"),
                        "legs": f.get("flights"),
                        "link": url,
                    }
                )
            return json.dumps(
                {"type": "flights", "query": args, "results": data, "link": url},
                ensure_ascii=False,
            )
        except Exception as e:
            self.log.debug("_search_flights error: %s", str(e))
            return json.dumps({"type": "flights", "query": args, "error": str(e)})

    def _search_hotels(self, args: dict) -> str:
        """Query Google Hotels via SerpApi and return structured hotels with links."""
        try:
            params = {
                "api_key": self.serp_key,
                "engine": "google_hotels",
                "q": args.get("destination"),
                "check_in_date": args.get("check_in_date"),
                "check_out_date": args.get("check_out_date"),
                "adults": args.get("guests", 2),
            }
            self.log.debug(
                "_search_hotels params: dest=%s in=%s out=%s adults=%s",
                params.get("q"),
                params.get("check_in_date"),
                params.get("check_out_date"),
                params.get("adults"),
            )
            res = GoogleSearch(params).get_dict()
            props = (res.get("properties") or [])[: self.topn]
            self.log.debug("_search_hotels results: %d properties", len(props))
            data = []
            for h in props:
                price_info = (h.get("prices", [{}]) or [{}])[0] or {}
                data.append(
                    {
                        "name": h.get("name"),
                        "rating": h.get("overall_rating"),
                        "reviews": h.get("reviews"),
                        "price_lowest": h.get("total_rate", {}).get("lowest"),
                        "source": price_info.get("source"),
                        "link": price_info.get("link"),
                    }
                )
            return json.dumps(
                {"type": "hotels", "query": args, "results": data}, ensure_ascii=False
            )
        except Exception as e:
            self.log.debug("_search_hotels error: %s", str(e))
            return json.dumps({"type": "hotels", "query": args, "error": str(e)})

    def _search_places(self, args: dict) -> str:
        """Query Google Maps/Local via SerpApi for places of interest and return structured results."""
        try:
            q = args.get("query")
            location = args.get("location")
            limit = int(args.get("limit", self.topn))
            params = {"api_key": self.serp_key, "engine": "google_local", "q": q}
            if location:
                params["location"] = location
            self.log.debug(
                "_search_places params: q=%s location=%s limit=%d", q, location, limit
            )
            res = GoogleSearch(params).get_dict()
            local = (res.get("local_results") or [])[:limit]
            self.log.debug("_search_places results: %d local results", len(local))
            data = []
            for p in local:
                data.append(
                    {
                        "title": p.get("title"),
                        "rating": p.get("rating"),
                        "reviews": p.get("reviews"),
                        "type": p.get("type"),
                        "link": p.get("link"),
                    }
                )
            return json.dumps(
                {"type": "places", "query": args, "results": data}, ensure_ascii=False
            )
        except Exception as e:
            self.log.debug("_search_places error: %s", str(e))
            return json.dumps({"type": "places", "query": args, "error": str(e)})

    def run_once(self, user_input: str) -> Optional[str]:
        """Process one user message, execute any requested tools, and return the final assistant response."""
        self.messages.append({"role": "user", "content": user_input})
        while True:
            self.log.debug("Sending chat request with %d messages", len(self.messages))
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tools,
                tool_choice="auto",
            )
            choice = resp.choices[0]
            msg = choice.message
            self.log.debug(
                "OpenAI finish_reason=%s", getattr(choice, "finish_reason", None)
            )
            if self.debug and msg.content:
                preview = msg.content.strip().replace("\n", " ")[:200]
                self.log.debug(
                    "Assistant preview: %s%s",
                    preview,
                    "..." if len(msg.content) > 200 else "",
                )

            # If the assistant requests tools, append that assistant message first
            if getattr(msg, "tool_calls", None):
                self.log.debug("Model requested %d tool call(s)", len(msg.tool_calls))
                # Log each tool call name and arguments (truncated)
                for tc in msg.tool_calls:
                    try:
                        args_preview = (tc.function.arguments or "").replace("\n", " ")[
                            :200
                        ]
                    except Exception:
                        args_preview = "<unparsable>"
                    self.log.debug(
                        "Tool call -> %s(args=%s%s)",
                        tc.function.name,
                        args_preview,
                        "..." if len(args_preview) == 200 else "",
                    )
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            tc.model_dump() if hasattr(tc, "model_dump") else tc
                            for tc in msg.tool_calls
                        ],
                    }
                )
                self.log.debug(
                    "Appended assistant tool_calls message (%d calls)",
                    len(msg.tool_calls),
                )

                def do_call(call):
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except Exception as e:
                        return call.id, json.dumps(
                            {"error": f"Invalid tool arguments: {e}"}
                        )
                    name = call.function.name
                    # Log execution with a truncated args preview
                    try:
                        args_preview = json.dumps(args, ensure_ascii=False)[:300]
                    except Exception:
                        args_preview = str(args)[:300]
                    self.log.debug(
                        "Executing tool %s with args=%s%s",
                        name,
                        args_preview,
                        "..." if len(args_preview) == 300 else "",
                    )
                    try:
                        if name == "search_web":
                            if "query" not in args:
                                raise KeyError("'query' is required")
                            content = self._search_web(args["query"])
                        elif name == "search_flights":
                            content = self._search_flights(args)
                        elif name == "search_hotels":
                            content = self._search_hotels(args)
                        elif name == "search_places":
                            content = self._search_places(args)
                        else:
                            content = json.dumps({"error": f"Unknown tool: {name}"})
                    except Exception as e:
                        content = json.dumps({"error": str(e)})
                    self.log.debug(
                        "Tool result <- %s(len=%d)",
                        name,
                        len(content) if isinstance(content, str) else -1,
                    )
                    return call.id, content

                with ThreadPoolExecutor() as pool:
                    futures = [pool.submit(do_call, tc) for tc in msg.tool_calls]
                    for fut in as_completed(futures):
                        call_id, content = fut.result()
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": content,
                            }
                        )
                        preview = content if isinstance(content, str) else str(content)
                        preview = preview.replace("\n", " ")[:800]
                        self.log.debug(
                            "Appended tool output for call_id=%s (%d chars) preview=%s%s",
                            call_id,
                            len(content) if isinstance(content, str) else -1,
                            preview,
                            "..." if len(preview) == 800 else "",
                        )
                # Loop and ask model to integrate tool outputs
                continue

            # Final answer
            if not getattr(msg, "tool_calls", None):
                self.log.debug("No tool calls in this turn; returning final answer.")
            answer = (msg.content or "").strip()
            self.messages.append({"role": "assistant", "content": answer})
            self.log.debug("Final answer length: %d chars", len(answer))
            return answer


def main():
    import argparse, json as pyjson

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-q", "--query", help="Single prompt; if omitted, enter interactive chat"
    )
    parser.add_argument(
        "-m", "--model", default="gpt-4o", choices=["gpt-4o", "gpt-4o-mini"]
    )
    parser.add_argument("-n", "--topn", type=int, default=10)
    parser.add_argument("-o", "--outfile", help="Write full JSON trace to file")
    parser.add_argument("-d", "--debug", action="store_true")
    args = parser.parse_args()

    agent = TravelAgent(model=args.model, topn=args.topn, debug=args.debug)

    def maybe_dump(path: str):
        if path:
            with open(path, "w") as f:
                pyjson.dump(agent.messages, f, indent=2)

    if args.query:
        out = agent.run_once(args.query)
        print(out)
        maybe_dump(args.outfile)
        return

    print("TravelAgent chat started. Type your query (or 'exit' to quit).")
    while True:
        try:
            user_input = input("\n> ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if user_input.strip().lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        answer = agent.run_once(user_input)
        print(answer)
    maybe_dump(args.outfile)


if __name__ == "__main__":
    main()
