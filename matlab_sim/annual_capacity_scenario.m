function summary = annual_capacity_scenario(target_annual_patients, doctors_per_station)
% ANNUAL_CAPACITY_SCENARIO  Relates this simulation's single-station
% model to the official problem statement's 100,000+ patients/year
% target.
%
% Deliberately does NOT simulate one giant station serving 100,000+
% patients/year alone -- at that volume a single screening station
% would be pushed far past its stable capacity (see the screening-
% station utilization math in the README), and an overloaded single
% queue produces runaway wait times that would swamp any other signal.
% Instead this answers the more realistic rural-deployment question:
% "how many stations like the one already validated in
% triage_capacity_sim.m would it take to reach this volume?" -- i.e.
% scale by replication, not by overloading one queue.
%
% Usage:
%   summary = annual_capacity_scenario();                  % target 100,000
%   summary = annual_capacity_scenario(150000);             % custom target
%   summary = annual_capacity_scenario(100000, [1 2 3]);    % + doctors/station
%
% Writes annual_capacity_scenario.json next to this file.

    if nargin < 1 || isempty(target_annual_patients)
        target_annual_patients = 100000;
    end
    if nargin < 2 || isempty(doctors_per_station)
        doctors_per_station = [1, 2, 3];
    end

    p = params();

    % One station's annual capacity, from parameters ALREADY validated
    % (as stable) by triage_capacity_sim.m's default run.
    station_annual_capacity = p.patients_per_hour * p.sim_hours * p.operating_days_per_year;
    stations_needed = ceil(target_annual_patients / station_annual_capacity);

    fprintf('Annual-scale scenario -- target: %d patients/year\n', target_annual_patients);
    fprintf('One station: %.0f patients/hour x %.0f hours/day x %d days/year (ASSUMED) = %.0f patients/year\n', ...
        p.patients_per_hour, p.sim_hours, p.operating_days_per_year, station_annual_capacity);
    fprintf('Stations needed in parallel: %d\n\n', stations_needed);

    n = numel(doctors_per_station);
    doctors_needed_total = zeros(1, n);
    fprintf('%-20s %-30s\n', 'Doctors/station', 'Total doctors needed system-wide');
    for k = 1:n
        doctors_needed_total(k) = stations_needed * doctors_per_station(k);
        fprintf('%-20d %-30d\n', doctors_per_station(k), doctors_needed_total(k));
    end

    fprintf('\nNote: doctors/station here is a staffing CHOICE, not a requirement --\n');
    fprintf('compare_doctor_scenarios() shows that under this simulation''s baseline\n');
    fprintf('workload, 1 doctor/station is already sufficient (no review bottleneck);\n');
    fprintf('more would only be needed under a busier case-mix like its stress scenario.\n');

    summary = struct();
    summary.target_annual_patients = target_annual_patients;
    summary.station_patients_per_hour = p.patients_per_hour;
    summary.station_sim_hours = p.sim_hours;
    summary.operating_days_per_year = p.operating_days_per_year;
    summary.station_annual_capacity = station_annual_capacity;
    summary.stations_needed = stations_needed;
    summary.doctors_per_station = doctors_per_station;
    summary.doctors_needed_total = doctors_needed_total;

    out_dir = fileparts(mfilename('fullpath'));
    fid = fopen(fullfile(out_dir, 'annual_capacity_scenario.json'), 'w');
    fprintf(fid, '%s', jsonencode(summary));
    fclose(fid);

    fprintf('\nWrote annual_capacity_scenario.json to %s\n', out_dir);
end
