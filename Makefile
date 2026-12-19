.PHONY: bench bench-quick bench-full test clean

bench: bench-quick

bench-quick:
	cargo run --release --bin loadgen -- \
		--requests 10000 --prefix-skew zipf:1.1 --pool 1000 --workers 8 \
		--results-dir results

bench-full:
	cargo run --release --bin loadgen -- \
		--requests 100000 --prefix-skew zipf:1.1 --pool 10000 --workers 8 \
		--concurrency 32 --results-dir results
	cargo run --release --bin loadgen -- \
		--requests 100000 --prefix-skew chat --pool 10000 --workers 8 \
		--concurrency 32 --results-dir results
	cargo run --release --bin loadgen -- \
		--requests 100000 --prefix-skew rag --pool 10000 --workers 8 \
		--concurrency 32 --results-dir results

test:
	cargo test --release

clean:
	cargo clean
	rm -rf results/*.md results/*.json
