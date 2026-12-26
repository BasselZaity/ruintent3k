# Relabelling instructions

Two Russian speakers label the sheets separately: one uses `sheet_annotator_A.csv`, the other `sheet_annotator_B.csv`. Do not discuss sentences until both have finished, and do not open the key file. The key shows the dataset label and the model answers, which would bias the labels.

Write one class in the `label` column:

- BookOrOrder: booking, or ordering a taxi, table, tickets or delivery
- SetReminder: reminder, alarm or timer
- GetInformation: weather, news, facts or exchange rates
- SmartHomeControl: light, temperature, curtains or devices
- Navigation: routes, addresses, traffic or distances
- PlayMedia: music, podcasts, video or radio
- CheckStatus: status of an order, flight, balance or parcel
- Communication: calls, messages or letters
- OOS: the assistant has no suitable function for the request

Agree on these two rules in writing before you start, and report them in the paper:

1. A reminder about a call or a meeting: SetReminder or Communication?
2. A playful request with the form of a command, such as asking to book something impossible: the class of the command, or OOS?

Use `comment` for sentences where two classes seem equally valid.
