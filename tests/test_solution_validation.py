from copy import deepcopy
import json

import pytest
from click.testing import CliRunner

from uhhc.models import Instance, Solution
from uhhc.adapters import normalize_instance
from uhhc.validator.cli import cli


def instance_data(
    *,
    caregivers: list[dict] | None = None,
    required_services: list[dict] | None = None,
    synchronization: dict | None = None,
    cost_components: dict | None = None,
) -> dict:
    caregivers = caregivers or [
        {
            "id": "c1",
            "abilities": ["s1"],
            "departing_point": "d",
            "arrival_point": "d",
        }
    ]
    required_services = required_services or [{"service": "s1", "duration": 10}]
    patient = {
        "id": "p1",
        "required_services": required_services,
        "distance_matrix_index": 1,
        "time_windows": [[0, 100]],
    }
    if synchronization is not None:
        patient["synchronization"] = synchronization

    return {
        "metadata": {
            "origin": "mankowska",
            "cost_components": cost_components
            or {
                "travel_time": 1,
                "total_tardiness": 1,
                "highest_tardiness": 1,
            },
        },
        "distances": [[0, 5], [5, 0]],
        "terminal_points": [{"id": "d", "distance_matrix_index": 0}],
        "caregivers": caregivers,
        "patients": [patient],
        "services": [
            {"id": service, "type": service, "default_duration": 10}
            for service in {"s1", "s2"}
        ],
    }


def solution_data(*, routes: list[dict] | None = None, include_costs: bool = True) -> dict:
    data = {
        "routes": routes
        or [
            {
                "caregiver_id": "c1",
                "locations": [
                    {
                        "patient": "p1",
                        "service": "s1",
                        "start_service_time": 5,
                        "end_service_time": 15,
                    }
                ],
            }
        ]
    }
    if include_costs:
        data["cost_components"] = {}
    return data


def test_hhc_solution_aliases_are_accepted_without_cost_components() -> None:
    instance = Instance.model_validate(instance_data())
    data = solution_data(
        routes=[
            {
                "caregiver_id": "c1",
                "locations": [
                    {
                        "patient_id": "p1",
                        "service_id": "s1",
                        "arrival_time": 5,
                        "departure_time": 15,
                    }
                ],
            }
        ],
        include_costs=False,
    )

    solution = Solution.model_validate(data)
    visit = solution.routes[0].locations[0]

    assert visit.patient == "p1"
    assert visit.service == "s1"
    assert visit.start_service_time == 5
    assert visit.end_service_time == 15

    solution.check_validity(instance)
    costs = solution.compute_costs(instance)

    assert costs["Total"].startswith("10")


def test_empty_caregiver_routes_are_valid_and_do_not_affect_costs() -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ]
        )
    )
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5,
                            "end_service_time": 15,
                        }
                    ],
                },
                {"caregiver_id": "c2", "locations": []},
            ]
        )
    )

    solution.check_validity(instance)
    costs = solution.compute_costs(instance)

    assert costs["traveled_distance"].startswith("10")
    assert costs["Total"].startswith("10")


def test_solution_validation_does_not_mutate_the_submitted_solution() -> None:
    instance = Instance.model_validate(instance_data())
    solution = Solution.model_validate(solution_data())
    before = deepcopy(solution.model_dump())

    solution.check_validity(instance)

    assert solution.model_dump() == before


def test_simultaneous_services_must_start_at_the_same_time() -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s2"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ],
            required_services=[
                {"service": "s1", "duration": 10},
                {"service": "s2", "duration": 10},
            ],
            synchronization={"type": "simultaneous"},
        )
    )
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5,
                            "end_service_time": 15,
                        }
                    ],
                },
                {
                    "caregiver_id": "c2",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s2",
                            "start_service_time": 6,
                            "end_service_time": 16,
                        }
                    ],
                },
            ]
        )
    )

    with pytest.raises(AssertionError, match="simultaneous"):
        solution.check_validity(instance)


def test_unqualified_caregiver_is_rejected_when_qualification_is_hard() -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s2"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ],
            cost_components={
                "travel_time": 1,
                "total_tardiness": 1,
                "highest_tardiness": 1,
                "qualification": "HARD",
            },
        )
    )
    solution = Solution.model_validate(solution_data())

    with pytest.raises(AssertionError, match="qualified|qualification"):
        solution.check_validity(instance)


def test_mandatory_patient_must_be_visited() -> None:
    data = instance_data()
    data["patients"].append(
        {
            "id": "p2",
            "required_services": [{"service": "s1", "duration": 10}],
            "distance_matrix_index": 2,
            "time_windows": [[0, 100]],
        }
    )
    data["distances"] = [[0, 5, 5], [5, 0, 1], [5, 1, 0]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(solution_data())

    with pytest.raises(AssertionError, match="p2.*not.*visited|not.*scheduled"):
        solution.check_validity(instance)


def test_visit_in_second_time_window_has_no_tardiness() -> None:
    data = instance_data()
    data["patients"][0]["time_windows"] = [[0, 20], [50, 70]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 55,
                            "end_service_time": 65,
                        }
                    ],
                }
            ]
        )
    )

    solution.check_validity(instance)
    costs = solution.compute_costs(instance)

    assert costs["total_tardiness"].startswith("0")


def test_visit_in_gap_uses_latest_started_window_for_tardiness() -> None:
    data = instance_data()
    data["patients"][0]["time_windows"] = [[0, 20], [50, 70]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 35,
                            "end_service_time": 45,
                        }
                    ],
                }
            ]
        )
    )

    solution.check_validity(instance)
    costs = solution.compute_costs(instance)

    assert costs["total_tardiness"].startswith("15")


def test_visit_before_first_time_window_is_rejected() -> None:
    data = instance_data()
    data["patients"][0]["time_windows"] = [[10, 30], [50, 70]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 9.5,
                            "end_service_time": 19.5,
                        }
                    ],
                }
            ]
        )
    )

    with pytest.raises(AssertionError, match="time window"):
        solution.check_validity(instance)


def test_double_services_must_use_the_same_patient_time_window() -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s2"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ],
            required_services=[
                {"service": "s1", "duration": 10},
                {"service": "s2", "duration": 10},
            ],
            synchronization={"type": "independent"},
        )
    )
    instance.patients[0].time_windows = (
        type(instance.patients[0].time_windows[0])(start=0, end=20),
        type(instance.patients[0].time_windows[0])(start=50, end=70),
    )
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5,
                            "end_service_time": 15,
                        }
                    ],
                },
                {
                    "caregiver_id": "c2",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s2",
                            "start_service_time": 55,
                            "end_service_time": 65,
                        }
                    ],
                },
            ]
        )
    )

    with pytest.raises(AssertionError, match="same time window"):
        solution.check_validity(instance)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda data: data["patients"][0].update(
                preferred_caregivers=["c2"]
            ),
            "not preferred",
        ),
        (
            lambda data: data["patients"][0].update(
                incompatible_caregivers=["c1"]
            ),
            "incompatible caregiver",
        ),
    ],
)
def test_hard_caregiver_relationships_are_rejected(
    mutation, message: str
) -> None:
    data = instance_data(
        caregivers=[
            {
                "id": "c1",
                "abilities": ["s1"],
                "departing_point": "d",
                "arrival_point": "d",
            },
            {
                "id": "c2",
                "abilities": ["s1"],
                "departing_point": "d",
                "arrival_point": "d",
            },
        ],
        cost_components={
            "caregiver_preferences": "HARD",
            "incompabilities": "HARD",
        },
    )
    mutation(data)
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(solution_data())

    with pytest.raises(AssertionError, match=message):
        solution.check_validity(instance)


def test_hard_working_time_violation_is_rejected() -> None:
    data = instance_data(
        caregivers=[
            {
                "id": "c1",
                "abilities": ["s1"],
                "departing_point": "d",
                "arrival_point": "d",
                "working_shift": [0, 18],
            }
        ],
        cost_components={"working_time": "HARD"},
    )
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(solution_data())

    with pytest.raises(AssertionError, match="working shift"):
        solution.check_validity(instance)


def test_hard_tardiness_violation_is_rejected() -> None:
    data = instance_data(cost_components={"total_tardiness": "HARD"})
    data["patients"][0]["time_windows"] = [[0, 20]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 25,
                            "end_service_time": 35,
                        }
                    ],
                }
            ]
        )
    )

    with pytest.raises(AssertionError, match="late"):
        solution.check_validity(instance)


def test_hard_missed_lunch_break_is_rejected() -> None:
    data = instance_data(cost_components={"missed_lunch_break": "HARD"})
    data["caregivers"][0]["lunch_break"] = True
    data["lunch_breaks"] = {"start": 30, "end": 40, "min_duration": 5}
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(solution_data())

    with pytest.raises(AssertionError, match="lunch break"):
        solution.check_validity(instance)


def test_missing_instance_cost_components_uses_neutral_weights() -> None:
    data = instance_data()
    data["metadata"].pop("cost_components")
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(solution_data())

    costs = solution.compute_costs(instance)

    assert costs["Total"].startswith("0")


def test_declared_solution_cost_mismatch_is_rejected() -> None:
    instance = Instance.model_validate(instance_data())
    data = solution_data()
    data["cost_components"]["travel_time"] = 999
    solution = Solution.model_validate(data)

    with pytest.raises(AssertionError, match="traveled_distance.*not consistent"):
        solution.compute_costs(instance)


def test_haddadene_instance_extensions_are_preserved() -> None:
    data = instance_data()
    data["metadata"]["origin"] = "haddadene"
    data["preferences_matrix"] = [[1.5]]
    data["patients"][0]["distance_matrix_index"] = 1
    data["patients"].insert(
        0,
        {
            "id": "p0",
            "required_services": [{"service": "s1", "duration": 10}],
            "distance_matrix_index": 0,
            "time_windows": [[0, 100]],
        },
    )
    data["distances"] = [[0, 1, 5], [1, 0, 1], [5, 1, 0]]

    with pytest.raises(ValueError):
        Instance.model_validate(data)

    data["patients"][0]["distance_matrix_index"] = 2
    data["patients"][1]["distance_matrix_index"] = 1
    instance = Instance.model_validate(data)

    assert [patient.id for patient in instance.patients] == ["p0", "p1"]
    assert instance.preferences_matrix == [[1.5]]


@pytest.mark.parametrize("second_start", [10, 30])
def test_no_overlap_services_require_the_configured_gap(second_start: int) -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s2"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ],
            required_services=[
                {"service": "s1", "duration": 10},
                {"service": "s2", "duration": 10},
            ],
            synchronization={
                "type": "no_overlap",
                "distance": {"min": 5, "max": 10},
            },
        )
    )
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5,
                            "end_service_time": 15,
                        }
                    ],
                },
                {
                    "caregiver_id": "c2",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s2",
                            "start_service_time": second_start,
                            "end_service_time": second_start + 10,
                        }
                    ],
                },
            ]
        )
    )

    with pytest.raises(AssertionError, match="non-overlapping"):
        solution.check_validity(instance)


def test_no_overlap_services_accept_either_service_order() -> None:
    instance = Instance.model_validate(
        instance_data(
            caregivers=[
                {
                    "id": "c1",
                    "abilities": ["s1"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
                {
                    "id": "c2",
                    "abilities": ["s2"],
                    "departing_point": "d",
                    "arrival_point": "d",
                },
            ],
            required_services=[
                {"service": "s1", "duration": 10},
                {"service": "s2", "duration": 10},
            ],
            synchronization={
                "type": "no_overlap",
                "distance": {"min": 5, "max": 10},
            },
        )
    )
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 25,
                            "end_service_time": 35,
                        }
                    ],
                },
                {
                    "caregiver_id": "c2",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s2",
                            "start_service_time": 10,
                            "end_service_time": 20,
                        }
                    ],
                },
            ]
        )
    )

    solution.check_validity(instance)


def test_raw_hhc_instance_is_normalized_to_mankowska_profile() -> None:
    raw = {
        "patients": [
            {
                "id": "p1",
                "time_window": [10, 100],
                "required_caregivers": [{"service": "s1", "duration": 10}],
            }
        ],
        "services": [{"id": "s1", "default_duration": 10}],
        "caregivers": [{"id": "c1", "abilities": ["s1"]}],
        "central_offices": [{"id": "d"}],
        "distances": [[0, 5], [5, 0]],
    }

    instance = normalize_instance(
        raw, origin="mankowska", name="InstanzVNS_HCSRP_10_1.json"
    )

    assert instance.metadata.origin == "mankowska"
    assert instance.metadata.name == "InstanzVNS_HCSRP_10_1"
    assert instance.metadata.cost_components.travel_time == 1 / 3
    assert instance.metadata.cost_components.total_tardiness == 1 / 3
    assert instance.metadata.cost_components.highest_tardiness == 1 / 3
    assert instance.caregivers[0].departing_point == "d"
    assert instance.caregivers[0].arrival_point == "d"
    assert instance.patients[0].time_windows[0].start == 10
    assert "central_offices" in raw
    assert "metadata" not in raw


def test_existing_canonical_instance_profile_is_preserved() -> None:
    raw = instance_data()
    raw["metadata"]["name"] = "canonical"

    instance = normalize_instance(raw, origin="Italian", name="ignored.json")

    assert instance.metadata.origin == "mankowska"
    assert instance.metadata.name == "canonical"


def test_default_absolute_tolerance_accepts_rounding_noise() -> None:
    data = instance_data()
    data["distances"][0][1] = 5.0
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5.0 - 5e-13,
                            "end_service_time": 15.0 - 5e-13,
                        }
                    ],
                }
            ]
        )
    )

    solution.check_validity(instance)
    solution.check_validity(instance, absolute_tolerance=1e-12)
    with pytest.raises(AssertionError, match="travel is feasible"):
        solution.check_validity(instance, absolute_tolerance=0)


def test_absolute_tolerance_can_be_overridden() -> None:
    instance = Instance.model_validate(instance_data())
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5.0 - 2e-12,
                            "end_service_time": 15.0 - 2e-12,
                        }
                    ],
                }
            ]
        )
    )

    with pytest.raises(AssertionError, match="travel is feasible"):
        solution.check_validity(instance)
    solution.check_validity(instance, absolute_tolerance=3e-12)


def test_rounding_noise_does_not_create_tardiness_or_waiting_cost() -> None:
    data = instance_data(
        cost_components={
            "travel_time": 1,
            "total_tardiness": 1,
            "highest_tardiness": 1,
            "total_waiting_time": 1,
        }
    )
    data["patients"][0]["time_windows"] = [[0, 5.0]]
    instance = Instance.model_validate(data)
    solution = Solution.model_validate(
        solution_data(
            routes=[
                {
                    "caregiver_id": "c1",
                    "locations": [
                        {
                            "patient": "p1",
                            "service": "s1",
                            "start_service_time": 5.0 + 5e-13,
                            "end_service_time": 15.0 + 5e-13,
                        }
                    ],
                }
            ]
        )
    )

    costs = solution.compute_costs(instance)

    assert costs["total_tardiness"].startswith("0")
    assert costs["total_waiting_time"].startswith("0")


def test_evaluate_returns_machine_readable_result(capsys) -> None:
    instance = Instance.model_validate(instance_data())
    solution = Solution.model_validate(solution_data())

    result = solution.evaluate(instance)

    assert capsys.readouterr().out == ""
    assert result == {
        "valid": True,
        "message": "Solution valid",
        "objective_value": 10,
        "cost_components": {
            "non_visited_optional_patients": 0,
            "total_tardiness": 0,
            "max_tardiness": 0,
            "traveled_distance": 10,
            "total_extra_time": 0,
            "max_idle_time": 0,
            "total_waiting_time": 0,
            "max_waiting_time": 0,
            "workload_balance": 0,
            "total_working_time": 20,
            "incompatible_caregiver": 0,
            "preferred_caregiver": 0,
            "qualifications": 0,
            "missed_lunch_breaks": 0,
        },
        "cost_weights": {
            "non_visited_optional_patients": 0,
            "total_tardiness": 1,
            "max_tardiness": 1,
            "traveled_distance": 1,
            "total_extra_time": 0,
            "max_idle_time": 0,
            "total_waiting_time": 0,
            "max_waiting_time": 0,
            "workload_balance": 0,
            "total_working_time": 0,
            "incompatible_caregiver": 0,
            "preferred_caregiver": 0,
            "qualifications": 0,
            "missed_lunch_breaks": 0,
        },
        "absolute_tolerance": 1e-12,
    }


@pytest.mark.parametrize("tolerance", [-1, float("inf"), float("nan")])
def test_absolute_tolerance_must_be_finite_and_non_negative(
    tolerance: float,
) -> None:
    instance = Instance.model_validate(instance_data())
    solution = Solution.model_validate(solution_data())

    with pytest.raises(ValueError, match="absolute_tolerance"):
        solution.check_validity(instance, absolute_tolerance=tolerance)


def test_validator_cli_json_output_and_invalid_exit_code(tmp_path) -> None:
    instance_path = tmp_path / "instance.json"
    solution_path = tmp_path / "solution.json"
    instance_path.write_text(json.dumps(instance_data()))
    solution_path.write_text(json.dumps(solution_data()))
    runner = CliRunner()

    valid = runner.invoke(
        cli,
        [
            "validator",
            "solution",
            str(instance_path),
            str(solution_path),
            "--json-output",
        ],
    )

    assert valid.exit_code == 0
    assert json.loads(valid.output)["valid"] is True

    invalid = solution_data()
    invalid["routes"][0]["locations"][0]["patient"] = "unknown"
    solution_path.write_text(json.dumps(invalid))
    rejected = runner.invoke(
        cli,
        ["validator", "solution", str(instance_path), str(solution_path)],
    )

    assert rejected.exit_code == 1
    assert "does not refer to the instance" in rejected.output
