import unittest

from option_scoring import (
    budget_candidate_combinations,
    compact_hotel_options,
    normalize_flight_options,
    parse_budget,
    parse_currency_code,
    parse_duration_minutes,
    pair_one_way_flights,
    rank_flight_options,
    rank_hotel_options,
)


class OptionScoringTests(unittest.TestCase):
    def test_parse_indian_budget_formats(self):
        self.assertEqual(parse_budget("INR 50,000"), 50000)
        self.assertEqual(parse_budget("₹1.2 lakh"), 120000)
        self.assertEqual(parse_budget("80k"), 80000)
        self.assertEqual(parse_currency_code("₹50,000"), "INR")
        self.assertEqual(parse_currency_code("USD 2,000"), "USD")
        self.assertIsNone(parse_currency_code("50,000"))

    def test_parse_duration_in_minutes(self):
        self.assertEqual(parse_duration_minutes("2 hr 25 min"), 145)
        self.assertEqual(parse_duration_minutes(135), 135)

    def test_normalize_google_flights_round_trip_payload(self):
        payload = {
            "best_flights": [{
                "flights": [{
                    "airline": "IndiGo",
                    "flight_number": "6E 123",
                    "departure_airport": {
                        "id": "DEL",
                        "time": "2026-12-10 08:15",
                    },
                    "arrival_airport": {
                        "id": "GOI",
                        "time": "2026-12-10 10:30",
                    },
                    "duration": 135,
                }],
                "layovers": [],
                "total_duration": 135,
                "price": 5400,
            }]
        }

        options = normalize_flight_options([payload], "round_trip")

        self.assertEqual(len(options), 1)
        self.assertEqual(options[0]["airline"], "IndiGo")
        self.assertEqual(options[0]["price"], 5400)
        self.assertEqual(options[0]["stops"], 0)
        self.assertEqual(options[0]["duration"], 135)
        self.assertTrue(options[0]["selectable"])

    def test_flight_rank_uses_only_available_attributes(self):
        options = [
            {"id": "cheap", "direction": "round_trip", "price": 4000, "duration": 150, "stops": 0},
            {"id": "expensive", "direction": "round_trip", "price": 7000, "duration": 240, "stops": 1},
        ]
        ranked = rank_flight_options(options)
        self.assertEqual(ranked[0]["id"], "cheap")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_hotel_compaction_keeps_unpriced_candidates(self):
        properties = [
            {
                "name": "Budget Inn",
                "totalRate": {"extractedLowest": 12000},
                "ratePerNight": {"extractedLowest": 3000},
                "overallRating": 4.1,
                "reviews": 250,
                "amenities": ["Wi-Fi"],
            },
            {
                "name": "Unpriced Hotel",
                "overallRating": 4.7,
                "reviews": 900,
                "amenities": ["Pool"],
            },
        ]
        options = compact_hotel_options(properties)
        self.assertEqual(len(options), 2)
        self.assertIsNone(options[1]["total_price"])
        ranked = rank_hotel_options(options)
        self.assertTrue(all("score" in item for item in ranked))

    def test_one_way_flights_are_paired_only_for_reverse_routes(self):
        outbound = [{
            "id": "out-1", "origin": "DEL", "destination": "GOI",
            "price": 5000, "currency": "INR", "score": 90,
        }]
        returning = [
            {
                "id": "return-1", "origin": "GOI", "destination": "DEL",
                "price": 6000, "currency": "INR", "score": 80,
            },
            {
                "id": "return-2", "origin": "BOM", "destination": "DEL",
                "price": 4000, "currency": "INR", "score": 95,
            },
        ]

        paired = pair_one_way_flights(outbound, returning)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["price"], 11000)
        self.assertEqual(paired[0]["outbound_flight_id"], "out-1")
        self.assertEqual(paired[0]["return_flight_id"], "return-1")

    def test_budget_combinations_respect_flexibility_and_currency(self):
        flights = [
            {"id": "f1", "price": 40000, "currency": "INR", "score": 90}
        ]
        hotels = [
            {"id": "h1", "total_price": 28000, "currency": "INR", "score": 80},
            {"id": "h2", "total_price": 10000, "currency": "USD", "score": 95},
        ]

        combos = budget_candidate_combinations(
            flights, hotels, "INR 60,000", flexibility=0.15
        )

        self.assertEqual(len(combos), 1)
        self.assertEqual(combos[0]["flight_hotel_subtotal"], 68000)
        self.assertEqual(combos[0]["budget_status"], "within_flexibility")


if __name__ == "__main__":
    unittest.main()
