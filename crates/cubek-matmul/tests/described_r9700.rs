//! Whether the described R9700 states what the real card does. A routine reads nothing else of a
//! device, so equal statements give equal answers. Nothing is launched.

#![cfg(feature = "test-hip")]

use cubek_std::devices::DescribedCard;

#[test]
fn the_described_r9700_states_what_the_real_card_states() {
    let client = cubecl::test_device().client();
    let identity = &client.properties().identity;
    if !identity.name.contains("R9700") || !identity.fingerprint.contains("gfx1201") {
        println!(
            "SKIPPED, nothing compared: the card is {:?} ({}), not an R9700",
            identity.name, identity.fingerprint
        );
        return;
    }
    let described = DescribedCard::R9700.to_hardware();

    // The marketing name and the bus address are this machine's.
    let mut real = client.properties().clone();
    real.identity.name = described.properties.identity.name.clone();
    real.identity.physical = described.properties.identity.physical.clone();

    assert_eq!(real, *described.properties);
    assert_eq!(*client.target_properties(), *described.target);
}
