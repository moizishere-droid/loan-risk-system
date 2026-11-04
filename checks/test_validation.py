"""Input contract regressions; no models, network or production DB required."""
import unittest
from pydantic import ValidationError
from api.schemas import NewApplicantInput, ExistingLoanInput

PAYLOAD=dict(cnic='4210112345671',loan_amnt=10000,loan_grade='A',loan_intent='PERSONAL',
    loan_percent_income=.9,person_income=50000,person_age=30,person_emp_length=5,
    person_home_ownership='RENT',cb_person_default_on_file='N',cb_person_cred_hist_length=5)


class ValidationTests(unittest.TestCase):
    def variants(self):
        return [(NewApplicantInput,{}),(ExistingLoanInput,{'loan_int_rate':12})]

    def test_cnic_and_ratio_are_consistent(self):
        for schema,extra in self.variants():
            model=schema(**(PAYLOAD|extra))
            self.assertEqual(model.cnic,'42101-1234567-1')
            self.assertEqual(model.loan_percent_income,.2)

    def test_unknown_categories_are_rejected(self):
        for schema,extra in self.variants():
            for invalid in [{'loan_intent':'UNKNOWN'},{'person_home_ownership':'UNKNOWN'}]:
                with self.subTest(invalid=invalid),self.assertRaises(ValidationError):
                    schema(**(PAYLOAD|extra|invalid))

    def test_nonfinite_values_are_rejected(self):
        for schema,extra in self.variants():
            for field in ['person_income','loan_amnt','person_emp_length','cb_person_cred_hist_length']:
                for value in [float('inf'),float('-inf'),float('nan')]:
                    with self.subTest(field=field,value=value),self.assertRaises(ValidationError):
                        schema(**(PAYLOAD|extra|{field:value}))

    def test_impossible_history_is_rejected(self):
        for schema,extra in self.variants():
            for field in ['person_emp_length','cb_person_cred_hist_length']:
                with self.subTest(field=field),self.assertRaises(ValidationError):
                    schema(**(PAYLOAD|extra|{field:13}))

    def test_extra_fields_cannot_enter_the_model(self):
        for schema,extra in self.variants():
            with self.assertRaises(ValidationError):
                schema(**(PAYLOAD|extra|{'loan_status':1}))

    def test_existing_loan_requires_a_valid_rate(self):
        for extra in [{},{'loan_int_rate':0},{'loan_int_rate':float('inf')}]:
            with self.subTest(extra=extra),self.assertRaises(ValidationError):
                ExistingLoanInput(**(PAYLOAD|extra))


if __name__=='__main__':
    unittest.main()
