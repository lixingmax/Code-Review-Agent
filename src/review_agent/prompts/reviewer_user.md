<other_changed_files>
${other_changed_files}
</other_changed_files>
<review_files>
${review_files}
</review_files>
### Review Checklist
Inspect changed code and relevant callers for concrete functional defects:
- **Correctness & Logic**: wrong conditions, inverted logic, boundary/null/empty handling, invalid state transitions.
- **Error Handling**: swallowed errors, exceptions escaping to callers, missing cleanup on failure paths.
- **Cross-File Contracts**: missing imports, mismatched signatures or return shapes, callers not updated.
- **Concurrency & Resources**: races, deadlocks, leaked tasks/handles, missing close hooks.
- **Security**: injection, path traversal, auth bypass, unsafe deserialization, secret leakage.
- **Dead/Ineffective Logic**: unreachable branches, no-op guards, redundant suppression.
Verify relevant leads against real source before reporting. Do not report style, formatting, naming, or other non-functional issues.
${extra_sections}
