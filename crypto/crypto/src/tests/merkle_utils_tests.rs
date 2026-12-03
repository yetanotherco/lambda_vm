use alloc::vec::Vec;
use math::field::{element::FieldElement, test_fields::u64_test_field::U64Field};

use crate::merkle_tree::utils::{build, complete_until_power_of_two};
use crate::tests::merkle_tests::TestBackend;

const MODULUS: u64 = 13;
type U64PF = U64Field<MODULUS>;
type FE = FieldElement<U64PF>;

#[test]
fn build_merkle_tree_one_element_must_succeed() {
    let mut nodes = [FE::zero()];

    build::<TestBackend<U64PF>>(&mut nodes, 1);
}

#[test]
// expected |1|2|3|4|5|5|5|5|
fn complete_the_length_of_a_list_of_fields_elements_to_be_a_power_of_two() {
    let values: Vec<FE> = (1..6).map(FE::new).collect();
    let hashed_leaves = complete_until_power_of_two(values);

    let mut expected_leaves = (1..6).map(FE::new).collect::<Vec<FE>>();
    expected_leaves.extend([FE::new(5); 3]);

    for (leaf, expected_leaves) in hashed_leaves.iter().zip(expected_leaves) {
        assert_eq!(*leaf, expected_leaves);
    }
}
