"""A write-review team of coding agents on Pulsing mailboxes, driven by code.

The coordinator (the director) is a program. It decides when the change exists, when
a review round is complete, when to send the change back and when to stop. The model
only writes content, as the workers: one writer, and one reviewer per check of a
checklist. The workers talk to the director through Pulsing actor mailboxes.
"""
