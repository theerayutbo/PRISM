from prism.adaptive_frequency import FrequencyScheduler

def state(a,b):
    return {"frequencies":[{"frequency_hz":100000,"status":a,"rank":6,"fit_count":24,"holdout_count":6},
                           {"frequency_hz":1000000,"status":b,"rank":3,"fit_count":4,"holdout_count":1}]}

def test_skip_pass_and_stop():
    s=FrequencyScheduler([100000,1000000],max_attempts_per_frequency=1)
    assert s.recommend(state("NUMERICAL_PASS","COLLECTING"))["frequency_hz"]==1000000
    s.record_attempt(1000000)
    assert s.recommend(state("NUMERICAL_PASS","COLLECTING"))["action"]=="STOP_BUDGET"
    assert s.recommend(state("NUMERICAL_PASS","NUMERICAL_PASS"))["action"]=="STOP_NUMERICAL_PASS"

def test_review():
    s=FrequencyScheduler([100000,1000000])
    assert s.recommend(state("NUMERICAL_PASS","INVESTIGATE_REFERENCE"))["action"]=="REVIEW"
