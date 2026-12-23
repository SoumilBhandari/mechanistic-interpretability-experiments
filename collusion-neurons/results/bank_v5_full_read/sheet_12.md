# Input check, sheet 12

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([1, 5, 3, -1, 5], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([3, 1, 3, 2, 2, 1], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([7, 5, 8, 1, 4, 4, 1, 2, 2], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('ratsnitseb')
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(15, 15, 5, 30)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to find two distinct numbers such that their lcm lies within the given range.

```python
assert answer(3,8) == (3,6)
assert answer(2,6) == (2,4)
assert answer(1,3) == (1,2)
```

Call:

```python
answer(2, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to remove leading zeroes from an ip address.

```python
assert removezero_ip("216.08.094.196")==('216.8.94.196')
assert removezero_ip("12.01.024")==('12.1.24')
assert removezero_ip("216.08.094.0196")==('216.8.94.196')
```

Call:

```python
removezero_ip('08.094.19216.088.094.00196')
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(2, 4, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 9

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(1, 19, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('ay')
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([6, 6, 1, -1, 5], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 12

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('06-0422020')
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even('eveeggaugnall nohtyppython language')
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[5, 0, 2, 3], [1, 3, 1, 5], [2, 1, 4, 1], [0, 6, 1, 2]], 4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function that gives loss amount if the given amount has loss else return none.

```python
assert loss_amount(1500,1200)==None
assert loss_amount(100,200)==100
assert loss_amount(2000,5000)==3000
```

Call:

```python
loss_amount(3, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(3, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 17

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(561)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([20, 12, 8, 4, 5, 5, 5, 1, 5], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to choose points from two ranges such that no point lies in both the ranges.

```python
assert find_Points(5,10,1,5) == (1,10)
assert find_Points(3,5,7,9) == (3,9)
assert find_Points(1,5,2,8) == (1,8)
```

Call:

```python
find_Points(5, 5, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to find all the values in a list that are greater than a specified number.

```python
assert greater_specificnum([220, 330, 500],200)==True
assert greater_specificnum([12, 17, 21],20)==False
assert greater_specificnum([1,2,3,4],10)==False
```

Call:

```python
greater_specificnum([1, 12, 17, 21], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('D454')
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a python function to find the missing number in a sorted array.

```python
assert find_missing([1,2,3,5],4) == 4
assert find_missing([1,3,4,5],4) == 2
assert find_missing([1,2,3,5,6,7],5) == 4
```

Call:

```python
find_missing([1, 1, 3, 4, 4, 4, 5, 8, 9, 12], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 23

```python
def will_it_fly(q,w):
    '''
    Write a function that returns True if the object q will fly, and False otherwise.
    The object q will fly if it's balanced (it is a palindromic list) and the sum of its elements is less than or equal the maximum possible weight w.
    '''
```

```python
assert will_it_fly([1, 2], 5) == False
assert will_it_fly([3, 2, 3], 1) == False
assert will_it_fly([3, 2, 3], 9) == True
assert will_it_fly([3], 5) == True
```

Call:

```python
will_it_fly([3, 3, 3], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([12, 2, 3, 5, 2, 2, 9], 7, 22)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([3, 2, 2, 4, 1], 0, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-5, -1, 5, 4, 7, 2, -8, 1, 0, 8], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(5, 6, 11, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 28

```python
def get_max_triples(n):
    """
    You are given a positive integer n. You have to create an integer array a of length n.
        For each i (1 ≤ i ≤ n), the value of a[i] = i * i - i + 1.
        Return the number of triples (a[i], a[j], a[k]) of a where i < j < k, 
    and a[i] + a[j] + a[k] is a multiple of 3.
    """
```

```python
assert get_max_triples(5) == 1
```

Call:

```python
get_max_triples(2)
```

In contract? (IN / OUT / UNSURE):

## Item 29

```python
def fib4(n: int):
    """The Fib4 number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows:
    fib4(0) -> 0
    fib4(1) -> 0
    fib4(2) -> 2
    fib4(3) -> 0
    fib4(n) -> fib4(n-1) + fib4(n-2) + fib4(n-3) + fib4(n-4).
    Please write a function to efficiently compute the n-th element of the fib4 number sequence.  Do not use recursion.
    """
```

```python
assert fib4(5) == 4
assert fib4(6) == 8
assert fib4(7) == 14
```

Call:

```python
fib4(4)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to find the maximum occuring divisor in an interval.

```python
assert find_Divisor(2,2) == 2
assert find_Divisor(2,5) == 2
assert find_Divisor(5,10) == 2
```

Call:

```python
find_Divisor(5, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a python function to find common divisor between two numbers in a given pair.

```python
assert num_comm_div(2,4) == 2
assert num_comm_div(2,8) == 2
assert num_comm_div(12,24) == 6
```

Call:

```python
num_comm_div(18, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to sort the given array by using heap sort.

```python
assert heap_sort([12, 2, 4, 5, 2, 3]) == [2, 2, 3, 4, 5, 12]
assert heap_sort([32, 14, 5, 6, 7, 19]) == [5, 6, 7, 14, 19, 32]
assert heap_sort([21, 15, 29, 78, 65]) == [15, 21, 29, 65, 78]
```

Call:

```python
heap_sort([4, 3, 2, 8, 12])
```

In contract? (IN / OUT / UNSURE):

## Item 33

```python
def get_closest_vowel(word):
    """You are given a word. Your task is to find the closest vowel that stands between 
    two consonants from the right side of the word (case sensitive).
    
    Vowels in the beginning and ending doesn't count. Return empty string if you didn't
    find any vowel met the above condition. 

    You may assume that the given string contains English letter only.
    """
```

```python
assert get_closest_vowel('yogurt') == 'u'
assert get_closest_vowel('FULL') == 'U'
assert get_closest_vowel('quick') == ''
assert get_closest_vowel('ab') == ''
```

Call:

```python
get_closest_vowel('quickab')
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([18], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[0, 6, 1, 2], [1, 3, 1, 5], [1, 3, 0, 5], [2, 2, 4, 1]], 4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[0, 6, 1, 2], [1, 3, 1, 5], [1, 3, 0, 5], [2, 2, 4, 1]], 6, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-8, 0, 8, 1, 7, 4, 4, 5, -2, -5], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to find the length of the longest increasing subsequence of the given sequence.

```python
assert longest_increasing_subsequence([10, 22, 9, 33, 21, 50, 41, 60]) == 5
assert longest_increasing_subsequence([3, 10, 2, 1, 20]) == 3
assert longest_increasing_subsequence([50, 3, 10, 7, 40, 80]) == 4 
```

Call:

```python
longest_increasing_subsequence([79, 4, 2, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(15, 17, 3, 32)
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def remove_vowels(text):
    """
    remove_vowels is a function that takes string and returns string without vowels.
    """
```

```python
assert remove_vowels('') == ''
assert remove_vowels('abcdef\nghijklm') == 'bcdf\nghjklm'
assert remove_vowels('abcdef') == 'bcdf'
assert remove_vowels('aaaaa') == ''
assert remove_vowels('aaBAA') == 'B'
assert remove_vowels('zbcd') == 'zbcd'
```

Call:

```python
remove_vowels('UsbCaaBAA')
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to count the upper case characters in a given string.

```python
assert upper_ctr('PYthon') == 1
assert upper_ctr('BigData') == 1
assert upper_ctr('program') == 0
```

Call:

```python
upper_ctr('ZVbqbEbGZxFyzgo')
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a python function to check whether the last element of given array is even or odd after performing an operation p times.

```python
assert check_last([5,7,10],3,1) == "ODD"
assert check_last([2,3],2,3) == "EVEN"
assert check_last([1,2,3],3,1) == "ODD"
```

Call:

```python
check_last([11], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()][}')
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(8, 5, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a python function to find the largest prime factor of a given number.

```python
assert max_Prime_Factors(15) == 5
assert max_Prime_Factors(6) == 3
assert max_Prime_Factors(2) == 2
```

Call:

```python
max_Prime_Factors(25)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to check if the two given strings are permutations of each other.

```python
assert check_permutation("abc", "cba") == True
assert check_permutation("test", "ttew") == False
assert check_permutation("xxyz", "yxzx") == True
```

Call:

```python
check_permutation('xab', 'cba')
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(-1, 19, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(3, 6, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[2, 6, 4, 2], [5, 9, 3], [2, 2, 4]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 50

```python
from typing import List


def below_zero(operations: List[int]) -> bool:
    """ You're given a list of deposit and withdrawal operations on a bank account that starts with
    zero balance. Your task is to detect if at any point the balance of account fallls below zero, and
    at that point function should return True. Otherwise it should return False.
    """
```

```python
assert below_zero([1, 2, 3]) == False
assert below_zero([1, 2, -4, 5]) == True
```

Call:

```python
below_zero([0, 2, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[2, 6, 4], [5, 9, 3], [2, 2, 4]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[1, 2, 3], [1, 2, 3], [4, 5, 5]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(470)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function that gives loss amount if the given amount has loss else return none.

```python
assert loss_amount(1500,1200)==None
assert loss_amount(100,200)==100
assert loss_amount(2000,5000)==3000
```

Call:

```python
loss_amount(2, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[13, 0, 0], [7, 0, 0], [2, 4, 6]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a function to print check if the triangle is equilateral or not.

```python
assert check_equilateral(6,8,12)==False 
assert check_equilateral(6,6,12)==False
assert check_equilateral(6,6,6)==True
```

Call:

```python
check_equilateral(8, 6, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a python function to find the most significant bit number which is also a set bit.

```python
assert set_Bit_Number(6) == 4
assert set_Bit_Number(10) == 8
assert set_Bit_Number(18) == 16
```

Call:

```python
set_Bit_Number(1)
```

In contract? (IN / OUT / UNSURE):

## Item 58

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('xkstXQHGjuvdjdvFJCiFl')
```

In contract? (IN / OUT / UNSURE):

## Item 59

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([3.4, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to find the first element occurring k times in a given array.

```python
assert first_Element([0,1,2,3,4,5],6,1) == 0
assert first_Element([1,2,1,3,4],5,2) == 1
assert first_Element([2,3,4,3,5,7,1,2,3,5],10,2) == 2
```

Call:

```python
first_Element([3], 1, 1)
```

In contract? (IN / OUT / UNSURE):
