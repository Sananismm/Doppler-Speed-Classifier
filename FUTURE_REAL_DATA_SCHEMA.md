# Future real movement-data schema

No synthetic rows are created for this schema. Future capture ingestion should support:

`capture_session_id, packet_id, transmitter_device_id, receiver_device_id, timestamp_utc, measured_speed_kmh, speed_measurement_source, gps_speed_kmh, direction, carrier_frequency_hz, bandwidth_hz, spreading_factor, coding_rate, transmit_power_dbm, receiver_gain_db, estimated_snr_db, estimated_rssi_dbm, cfo_hz, environment, line_of_sight, distance_m, route_id, trial_id, raw_iq_path`

The measured-speed field must identify its source and uncertainty. Speed labels must be linked to capture time and packet IDs; they must not be inferred from the synthetic generator.
