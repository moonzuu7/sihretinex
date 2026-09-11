function p = params()
% PARAMS  Shared parameters for the Retinex rural screening-camp
% capacity simulation (triage_capacity_sim.m).
%
% Values are labeled MEASURED (taken from this repo's own data) or
% ASSUMED (prototype placeholders). Do not present ASSUMED values as
% clinically validated -- they exist so the simulation runs, and
% should be replaced with real field/clinical numbers before any
% capacity claim is used outside a hackathon demo.

    p = struct();

    % --- Arrivals -------------------------------------------------
    p.patients_per_hour = 12;      % ASSUMED: one plausible rural camp scenario
    p.sim_hours = 8;                % ASSUMED: one working day

    % --- Capture station --------------------------------------------
    p.capture_time_mean_min = 3.0;  % ASSUMED: time to position patient + shoot
    p.capture_time_std_min  = 0.5;  % ASSUMED

    % --- Quality gate -------------------------------------------------
    % MEASURED: running backend/quality_enhancement.py's calibrated
    % quality gate (blur_threshold=15.0) over all 455 real images in
    % datasets/IDRiD/Original images gives a 87.5% (398/455) first-pass
    % rate. Retake probability = 1 - pass rate.
    p.quality_pass_rate = 0.875;

    % --- Network / upload ---------------------------------------------------
    % ASSUMED: time to upload one captured fundus image from a rural camp
    % to wherever AI inference runs, over typical rural mobile/satellite
    % connectivity. Modeled as a per-patient delay, not a shared-bandwidth
    % queue -- good enough for a capacity-scenario prototype, not a network
    % engineering study.
    p.upload_delay_mean_sec = 8.0;  % ASSUMED
    p.upload_delay_std_sec  = 3.0;  % ASSUMED: connectivity variability

    % --- AI screening ----------------------------------------------------
    p.ai_inference_time_sec = 3.0;  % ASSUMED: replace with a timed measurement
    % of DRModelEngine.predict() on your machine

    % --- Doctor review -------------------------------------------------------
    % ASSUMED: only patients flagged urgent (see urgent_grades below) enter
    % this stage. Modeled as a genuine multi-server queue -- each referred
    % patient goes to whichever of num_doctors becomes free soonest -- so
    % this is where a review-capacity bottleneck actually shows up.
    p.doctor_review_time_mean_min = 4.0;  % ASSUMED: time for one doctor to review one case
    p.doctor_review_time_std_min  = 1.5;  % ASSUMED
    p.num_doctors = 1;                     % ASSUMED: review capacity for the base scenario

    % --- Severity distribution ------------------------------------------
    % ASSUMED: placeholder split, loosely informed by backend/evaluate.py's
    % measured referable-DR result on the real 80-image IDRiD test set
    % (58.75% accuracy, 86.89% sensitivity / 89.47% specificity for
    % referable DR -- see output/eval/metrics.json) but NOT a direct
    % substitution of that result, since this is a per-PATIENT severity
    % mix assumption for a simulated camp, not a model performance
    % metric. Replace with real field epidemiology data before using
    % this for anything beyond a demo.
    % Order: [No DR, Mild, Moderate, Severe, Proliferative DR]
    p.grade_distribution = [0.50, 0.20, 0.15, 0.10, 0.05];
    p.urgent_grades = [3, 4];       % Severe, Proliferative DR -> priority referral

    % --- Annual-scale planning ------------------------------------------
    % ASSUMED: operating days/year for one screening station (camp),
    % leaving margin for holidays, maintenance, and travel between
    % rural sites. Used by annual_capacity_scenario.m to relate this
    % single-station model to the official problem statement's
    % 100,000+ patients/year target.
    p.operating_days_per_year = 300;  % ASSUMED
end
